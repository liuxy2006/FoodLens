"""SmolVLM 多模态加载、仅答案监督的批处理。依赖按需导入。"""
from .interfaces import user_messages
from .schema import parse_output
from .training_safety import (inspect_backbone, exact_target_pattern, validate_adapter_config,
                              audit_trainable_parameters)


def load_backbone(model_path, device='cpu', revision=None, allow_download=False, processor_path=None):
    import torch
    from transformers import AutoConfig, AutoProcessor, Idefics3ForConditionalGeneration
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if device == 'xpu' and not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
        raise RuntimeError('Intel XPU unavailable; use CPU or a supported training host')
    kwargs = {'local_files_only': not allow_download, 'revision': revision}
    config = AutoConfig.from_pretrained(model_path, **kwargs)
    if config.model_type != 'idefics3':
        raise ValueError(f'{model_path}: expected an Idefics3 config, found {config.model_type!r}')
    processor = AutoProcessor.from_pretrained(processor_path or model_path, **kwargs)
    processor.tokenizer.padding_side = 'right'
    model = Idefics3ForConditionalGeneration.from_pretrained(
        model_path, config=config, torch_dtype=torch.float32, attn_implementation='eager', **kwargs)
    # 默认 float32，CPU/Intel 环境不假设支持 CUDA 量化或半精度。
    model.to(device)
    return model, processor


def configure_lora(model, config, adapter=None):
    """先审计真实模型、冻结原参数，再精确注入语言模型 LoRA。"""
    import json
    from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
    inventory = inspect_backbone(model)
    targets = inventory['lora_targets']
    print('Runtime named_modules:', json.dumps(inventory['module_names']))
    print('Exact text_model LoRA targets:', json.dumps(targets))
    if adapter:
        saved_config = PeftConfig.from_pretrained(adapter, local_files_only=True)
        validate_adapter_config(saved_config, inventory, config)
    originals = list(model.parameters())
    for parameter in originals:
        parameter.requires_grad_(False)
        parameter.grad = None
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True, local_files_only=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=config['lora_r'], lora_alpha=config['lora_alpha'], lora_dropout=config['lora_dropout'],
            target_modules=exact_target_pattern(targets), task_type='CAUSAL_LM', bias='none'))
    remaining = {id(parameter) for parameter in model.parameters()}
    if any(id(parameter) not in remaining or parameter.requires_grad for parameter in originals):
        raise ValueError('original backbone parameters must remain present and frozen after LoRA injection')
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    model._foodlens_backbone_inventory = inventory
    audit = audit_trainable_parameters(model, targets, config['lora_r'])
    print('Training scope audit:', json.dumps(audit, indent=2))
    return model, targets


def answer_start(full_ids, prompt_ids):
    """图像 token 展开后仍须严格前缀相同，否则拒绝产生错误监督。"""
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError('chat template prompt is not an exact token prefix')
    if len(full_ids) <= len(prompt_ids):
        raise ValueError('no supervised answer tokens')
    return len(prompt_ids)


def verify_answer_text(decoded, expected):
    """核对真实被监督的 token 解码结果，不能仅凭 loss 有限判断标签正确。"""
    if parse_output(decoded) != parse_output(expected):
        raise ValueError('supervised token text differs from JSON target')


class SupervisedCollator:
    def __init__(self, processor, max_length=4096, verify_answers=False):
        self.processor, self.max_length = processor, max_length
        self.verify_answers = verify_answers
        self.last_answer_audit = []

    def __call__(self, examples):
        prompts, texts = [], []
        for row in examples:
            messages = user_messages()
            prompts.append(self.processor.apply_chat_template(messages, add_generation_prompt=True))
            messages = messages + [{'role': 'assistant', 'content': [{'type': 'text', 'text': row['target_text']}]}]
            texts.append(self.processor.apply_chat_template(messages, add_generation_prompt=False))
        images = [[row['image']] for row in examples]
        if getattr(getattr(self.processor, 'tokenizer', None), 'padding_side', 'right') != 'right':
            raise ValueError('supervised collator requires right padding')
        batch = self.processor(text=texts, images=images, padding=True, truncation=False, return_tensors='pt')
        prefix = self.processor(text=prompts, images=images, padding=True, truncation=False, return_tensors='pt')
        if batch['input_ids'].shape[1] > self.max_length:
            raise ValueError('sequence too long; increase max_length instead of truncating image/answer tokens')
        labels = batch['input_ids'].clone()
        for i in range(len(examples)):
            full_ids = batch['input_ids'][i][batch['attention_mask'][i].bool()].tolist()
            prompt_ids = prefix['input_ids'][i][prefix['attention_mask'][i].bool()].tolist()
            start = answer_start(full_ids, prompt_ids)
            labels[i, :start] = -100
        labels[batch['attention_mask'] == 0] = -100
        self.last_answer_audit = []
        if self.verify_answers:
            for i, row in enumerate(examples):
                ids = labels[i][labels[i] != -100].tolist()
                decoded = self.processor.tokenizer.decode(ids, skip_special_tokens=True)
                verify_answer_text(decoded, row['target_text'])
                self.last_answer_audit.append({'decoded_supervision': decoded, 'matches_target': True,
                                               'supervised_tokens': len(ids)})
        batch['labels'] = labels
        return batch
