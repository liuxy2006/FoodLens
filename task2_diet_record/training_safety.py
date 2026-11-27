"""根据真实模型对象检查训练边界；不依赖 GPU，也不加载模型。"""
import re


VISION_PARTS = {'vision_model', 'vision_encoder', 'vision_tower'}
CONNECTOR_PARTS = {'connector', 'projector', 'multi_modal_projector', 'modality_projection'}


def parameter_scope(name):
    parts = set(name.split('.'))
    if parts & VISION_PARTS:
        return 'vision_encoder'
    if parts & CONNECTOR_PARTS:
        return 'vision_connector'
    if 'text_model' in parts:
        return 'text_model'
    return 'other'


def inspect_backbone(model):
    """读取 named_modules/named_parameters，不从配置文件推测模块路径。"""
    modules = [name for name, _ in model.named_modules()]
    parameters = [{'name': name, 'shape': list(p.shape), 'numel': p.numel(),
                   'requires_grad': p.requires_grad, 'scope': parameter_scope(name)}
                  for name, p in model.named_parameters()]
    targets = [name for name in modules if parameter_scope(name) == 'text_model'
               and name.rsplit('.', 1)[-1] in ('q_proj', 'v_proj')]
    # 当前只支持 SmolVLM 已明确分离的三个组件；未知结构必须人工审核。
    for scope in ('vision_encoder', 'vision_connector', 'text_model'):
        if not any(p['scope'] == scope for p in parameters):
            raise ValueError(f'cannot identify SmolVLM {scope} parameters from runtime model')
    text_roots = [name for name in modules if name.rsplit('.', 1)[-1] == 'text_model'
                  and parameter_scope(name) == 'text_model']
    if len(text_roots) != 1 or any(not name.startswith(text_roots[0] + '.') for name in targets):
        raise ValueError('expected exactly one runtime text_model root')
    if not targets or {name.rsplit('.', 1)[-1] for name in targets} != {'q_proj', 'v_proj'}:
        raise ValueError('no supported SmolVLM text attention targets found')
    if any('lora_' in p['name'] for p in parameters):
        raise ValueError('expected an original backbone without existing LoRA modules')
    return {'module_names': modules, 'parameters': parameters, 'lora_targets': targets}


def exact_target_pattern(targets):
    """PEFT 字符串使用 fullmatch；转义点号并锚定完整路径，避免后缀误匹配。"""
    return '^(?:' + '|'.join(re.escape(name) for name in targets) + ')$'


def validate_adapter_config(adapter_config, inventory, config):
    """恢复旧 adapter 前核验实际匹配范围；兼容旧版保存的完整路径列表。"""
    targets = set(inventory['lora_targets'])
    selected = adapter_config.target_modules
    if isinstance(selected, str):
        matched = {name for name in inventory['module_names'] if re.fullmatch(selected, name)}
    elif isinstance(selected, (list, set, tuple)) and set(selected) == targets:
        matched = {name for name in inventory['module_names']
                   if any(name == target or name.endswith('.' + target) for target in selected)}
    else:
        raise ValueError('adapter must use exact text_model q_proj/v_proj target paths')
    if matched != targets:
        raise ValueError('adapter targets escape the exact text_model q_proj/v_proj scope')
    for key, expected in (('r', config['lora_r']), ('lora_alpha', config['lora_alpha']),
                          ('lora_dropout', config['lora_dropout']), ('bias', 'none')):
        if getattr(adapter_config, key, None) != expected:
            raise ValueError(f'adapter configuration mismatch: {key}')
    for key in ('modules_to_save', 'rank_pattern', 'alpha_pattern', 'use_dora', 'use_rslora',
                'layers_to_transform', 'layers_pattern', 'layer_replication', 'target_parameters',
                'exclude_modules', 'lora_bias'):
        if getattr(adapter_config, key, None):
            raise ValueError(f'unsupported adapter configuration: {key}')
    if getattr(adapter_config, 'peft_type', None) != 'LORA':
        raise ValueError('only a LoRA adapter can be resumed')


def audit_trainable_parameters(model, targets, rank=8):
    """只允许默认 adapter 的 A/B 矩阵训练；连冻结的越界 LoRA 也拒绝。"""
    allowed = {f'{target}.lora_{side}.default.weight' for target in targets for side in ('A', 'B')}
    if not targets or any(parameter_scope(name) != 'text_model'
                          or name.rsplit('.', 1)[-1] not in ('q_proj', 'v_proj') for name in targets):
        raise ValueError('invalid text_model LoRA targets')
    counts = dict.fromkeys(('total_parameters', 'trainable_parameters', 'frozen_parameters',
                           'vision_encoder_trainable_parameters', 'vision_connector_trainable_parameters',
                           'text_model_lora_trainable_parameters'), 0)
    names, found = [], set()
    for name, parameter in model.named_parameters():
        # PEFT 的包装前缀固定；不能用任意 endswith 接受未知的嵌套模型。
        canonical = name.removeprefix('base_model.model.')
        expected = canonical in allowed
        if 'lora_' in name and not expected:
            raise ValueError(f'LoRA outside expected text_model scope: {name}')
        if parameter.requires_grad != expected:
            raise ValueError(f'unexpected trainability (only text_model LoRA is allowed): {name}')
        count = parameter.numel()
        counts['total_parameters'] += count
        counts['trainable_parameters' if parameter.requires_grad else 'frozen_parameters'] += count
        if expected:
            shape = tuple(parameter.shape)
            side = canonical.split('.')[-3]
            if len(shape) != 2 or shape[0 if side == 'lora_A' else 1] != rank:
                raise ValueError(f'unexpected LoRA rank/shape: {name}: {shape}')
            names.append(name)
            found.add(canonical)
            counts['text_model_lora_trainable_parameters'] += count
        scope = parameter_scope(name)
        if parameter.requires_grad and scope in ('vision_encoder', 'vision_connector'):
            counts[f'{scope}_trainable_parameters'] += count
    if found != allowed or not counts['trainable_parameters']:
        raise ValueError('missing expected text_model LoRA parameters')
    if counts['trainable_parameters'] >= counts['total_parameters']:
        raise ValueError('full parameter training is forbidden')
    return {**counts, 'trainable_ratio': counts['trainable_parameters'] / counts['total_parameters'],
            'trainable_parameter_names': names}


def verify_optimizer(model, optimizer, audit):
    names = set(audit['trainable_parameter_names'])
    expected = {id(p) for name, p in model.named_parameters() if name in names}
    actual = [p for group in optimizer.param_groups for p in group['params']]
    if (len(expected) != len(names) or len(actual) != len(expected) or {id(p) for p in actual} != expected
            or any(not p.requires_grad for p in actual)):
        raise ValueError('optimizer must contain exactly the expected trainable LoRA parameters')


def build_safe_optimizer(model, targets, config, optimizer_factory=None):
    """检查必须先于优化器构造，错误配置不能进入训练。"""
    audit = audit_trainable_parameters(model, targets, config['lora_r'])
    if optimizer_factory is None:
        from torch.optim import AdamW
        optimizer_factory = AdamW
    optimizer = optimizer_factory([p for p in model.parameters() if p.requires_grad], lr=config['learning_rate'])
    verify_optimizer(model, optimizer, audit)
    return optimizer, audit


def verify_backward_scope(model, targets, audit, rank=8):
    """每次 backward 后、step 前强制检查，冻结参数连零梯度张量都不应存在。"""
    current = audit_trainable_parameters(model, targets, rank)
    if current != audit:
        raise ValueError('training parameter scope changed after initialization')
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad and parameter.grad is not None:
            raise ValueError(f'frozen parameter received a gradient: {name}')
        if parameter.requires_grad and parameter.grad is None:
            raise ValueError(f'expected LoRA parameter has no gradient: {name}')
    return {'frozen_parameters_have_no_gradient': True, 'only_text_lora_has_gradients': True}
