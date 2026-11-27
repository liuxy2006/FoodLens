"""模型/PEFT/优化器替身测试：不导入 torch，不下载权重，不训练模型。"""
import contextlib
import copy
import io
import math
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from task2_diet_record.training_safety import (
    inspect_backbone, exact_target_pattern, audit_trainable_parameters,
    build_safe_optimizer, verify_backward_scope, verify_optimizer, validate_adapter_config,
)
from task2_diet_record.vlm import configure_lora


CONFIG = {'lora_r': 8, 'lora_alpha': 16, 'lora_dropout': 0.05, 'learning_rate': 1e-4}


class ParameterStub:
    def __init__(self, shape=(4, 4), requires_grad=True):
        self.shape, self.requires_grad, self.grad = shape, requires_grad, None

    def numel(self):
        return math.prod(self.shape)

    def requires_grad_(self, value):
        self.requires_grad = value
        return self


class ModelStub:
    def __init__(self):
        self.weights = {name: ParameterStub() for name in (
            'model.vision_model.layers.0.self_attn.q_proj.weight',
            'model.vision_model.layers.0.self_attn.v_proj.weight',
            'model.connector.modality_projection.weight',
            'model.text_model.layers.0.self_attn.q_proj.weight',
            'model.text_model.layers.0.self_attn.v_proj.weight',
            'model.text_model.layers.0.self_attn.k_proj.weight',
            'model.text_model.embed_tokens.weight', 'lm_head.weight')}
        self.config = SimpleNamespace(use_cache=True)

    def named_parameters(self):
        return list(self.weights.items())

    def parameters(self):
        return list(self.weights.values())

    def named_modules(self):
        names = {''}
        for name in self.weights:
            parts = name.split('.')
            names.update('.'.join(parts[:i]) for i in range(1, len(parts)))
        return [(name, object()) for name in sorted(names)]

    def enable_input_require_grads(self):
        self.input_grad_enabled = True

    def gradient_checkpointing_enable(self, **kwargs):
        self.checkpointing = kwargs


def inject_stub(model, config):
    modules = [name for name, _ in model.named_modules()]
    targets = config.target_modules
    matches = [name for name in modules if (re.fullmatch(targets, name) if isinstance(targets, str)
               else any(name == target or name.endswith('.' + target) for target in targets))]
    for name in matches:
        model.weights[name + '.base_layer.weight'] = model.weights.pop(name + '.weight')
        model.weights[name + '.lora_A.default.weight'] = ParameterStub((config.r, 4))
        model.weights[name + '.lora_B.default.weight'] = ParameterStub((4, config.r))
    model.weights = {'base_model.model.' + name: p for name, p in model.weights.items()}
    return model


def peft_stub(targets=None):
    saved = SimpleNamespace(target_modules=targets, r=8, lora_alpha=16, lora_dropout=0.05,
                            bias='none', peft_type='LORA')
    return SimpleNamespace(
        LoraConfig=lambda **kwargs: SimpleNamespace(**kwargs),
        PeftConfig=SimpleNamespace(from_pretrained=Mock(return_value=saved)),
        PeftModel=SimpleNamespace(from_pretrained=Mock(side_effect=lambda model, *args, **kwargs: inject_stub(model, saved))),
        get_peft_model=Mock(side_effect=inject_stub),
    )


def configured_stub():
    with patch.dict(sys.modules, {'peft': peft_stub()}), contextlib.redirect_stdout(io.StringIO()):
        return configure_lora(ModelStub(), CONFIG)


class TrainingSafetyTests(unittest.TestCase):
    def test_runtime_inventory_and_exact_regex_exclude_same_names_elsewhere(self):
        model = ModelStub()
        for name in ('model.not_text_model.q_proj.weight', 'model.vision_model.text_model.q_proj.weight',
                     'model.projector.text_model.v_proj.weight'):
            model.weights[name] = ParameterStub()
        inventory = inspect_backbone(model)
        self.assertEqual(len(inventory['lora_targets']), 2)
        regex = exact_target_pattern(inventory['lora_targets'])
        matches = [name for name, _ in model.named_modules() if re.fullmatch(regex, name)]
        self.assertEqual(matches, inventory['lora_targets'])
        self.assertFalse(re.fullmatch(regex, 'prefix.' + matches[0]))
        self.assertFalse(re.fullmatch(regex, matches[0].replace('.', 'x')))

    def test_original_parameters_frozen_before_peft_injection(self):
        model = ModelStub()
        original = list(model.parameters())
        fake = peft_stub()
        def inject(base, config):
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in original))
            return inject_stub(base, config)
        fake.get_peft_model.side_effect = inject
        with patch.dict(sys.modules, {'peft': fake}), contextlib.redirect_stdout(io.StringIO()) as output:
            model, targets = configure_lora(model, CONFIG)
        self.assertIn('Runtime named_modules', output.getvalue())
        self.assertIn('trainable_parameter_names', output.getvalue())
        self.assertTrue(all(not p.requires_grad for p in original))
        self.assertTrue(model.input_grad_enabled)
        self.assertFalse(model.config.use_cache)
        self.assertEqual(model.checkpointing['gradient_checkpointing_kwargs'], {'use_reentrant': False})
        audit = audit_trainable_parameters(model, targets)
        self.assertEqual(audit['total_parameters'], 256)
        self.assertEqual(audit['trainable_parameters'], 128)
        self.assertEqual(audit['frozen_parameters'], 128)
        self.assertEqual(audit['text_model_lora_trainable_parameters'], 128)
        self.assertEqual(audit['vision_encoder_trainable_parameters'], 0)
        self.assertEqual(audit['vision_connector_trainable_parameters'], 0)
        self.assertEqual(len(audit['trainable_parameter_names']), 4)

    def test_every_other_parameter_is_forbidden_when_trainable(self):
        model, targets = configured_stub()
        for name, p in model.named_parameters():
            if 'lora_' in name:
                continue
            with self.subTest(name=name):
                p.requires_grad = True
                with self.assertRaisesRegex(ValueError, 'unexpected trainability'):
                    audit_trainable_parameters(model, targets)
                p.requires_grad = False

    def test_even_frozen_vision_lora_is_rejected(self):
        model, targets = configured_stub()
        model.weights['base_model.model.model.vision_model.q_proj.lora_A.default.weight'] = ParameterStub((8, 4), False)
        with self.assertRaisesRegex(ValueError, 'outside expected'):
            audit_trainable_parameters(model, targets)

    def test_missing_lora_wrong_rank_and_frozen_adapter_stop(self):
        for failure in ('missing', 'rank', 'frozen'):
            model, targets = configured_stub()
            name = next(name for name in model.weights if 'lora_A' in name)
            if failure == 'missing':
                model.weights.pop(name)
            elif failure == 'rank':
                model.weights[name].shape = (4, 4)
            else:
                model.weights[name].requires_grad = False
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                audit_trainable_parameters(model, targets)

    def test_optimizer_contains_exact_expected_parameters(self):
        model, targets = configured_stub()
        factory = Mock(side_effect=lambda params, **kwargs: SimpleNamespace(param_groups=[{'params': params}]))
        optimizer, audit = build_safe_optimizer(model, targets, CONFIG, factory)
        self.assertEqual(factory.call_args.kwargs, {'lr': 1e-4})
        verify_optimizer(model, optimizer, audit)
        optimizer.param_groups[0]['params'].append(next(p for p in model.parameters() if not p.requires_grad))
        with self.assertRaisesRegex(ValueError, 'optimizer'):
            verify_optimizer(model, optimizer, audit)

    def test_optimizer_missing_or_duplicate_parameter_is_rejected(self):
        for duplicate in (False, True):
            model, targets = configured_stub()
            params = [p for p in model.parameters() if p.requires_grad]
            audit = audit_trainable_parameters(model, targets)
            params = params + [params[0]] if duplicate else params[:-1]
            with self.assertRaisesRegex(ValueError, 'optimizer'):
                verify_optimizer(model, SimpleNamespace(param_groups=[{'params': params}]), audit)

    def test_invalid_scope_stops_before_optimizer_creation(self):
        model, targets = configured_stub()
        next(p for name, p in model.named_parameters() if 'connector' in name).requires_grad = True
        factory = Mock()
        with self.assertRaisesRegex(ValueError, 'unexpected trainability'):
            build_safe_optimizer(model, targets, CONFIG, factory)
        factory.assert_not_called()

    def test_backward_rejects_any_frozen_gradient_or_missing_lora_gradient(self):
        model, targets = configured_stub()
        audit = audit_trainable_parameters(model, targets)
        for p in model.parameters():
            p.grad = object() if p.requires_grad else None
        self.assertTrue(verify_backward_scope(model, targets, audit)['only_text_lora_has_gradients'])
        for name, p in model.named_parameters():
            previous = p.grad
            p.grad = None if p.requires_grad else object()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'gradient'):
                verify_backward_scope(model, targets, audit)
            p.grad = previous

    def test_backward_detects_unfreeze_after_initialization(self):
        model, targets = configured_stub()
        audit = audit_trainable_parameters(model, targets)
        for p in model.parameters():
            p.requires_grad = True
        with self.assertRaises(ValueError):
            verify_backward_scope(model, targets, audit)

    def test_old_exact_path_adapter_is_validated_before_local_resume(self):
        base = ModelStub()
        targets = inspect_backbone(base)['lora_targets']
        fake = peft_stub(targets)
        with patch.dict(sys.modules, {'peft': fake}), contextlib.redirect_stdout(io.StringIO()):
            model, actual = configure_lora(base, CONFIG, 'checkpoint')
        self.assertEqual(actual, targets)
        fake.PeftConfig.from_pretrained.assert_called_once_with('checkpoint', local_files_only=True)
        self.assertTrue(fake.PeftModel.from_pretrained.call_args.kwargs['is_trainable'])
        self.assertTrue(fake.PeftModel.from_pretrained.call_args.kwargs['local_files_only'])
        self.assertEqual(audit_trainable_parameters(model, targets)['trainable_parameters'], 128)

    def test_unsafe_adapter_config_never_injects(self):
        base = ModelStub()
        inventory = inspect_backbone(base)
        for selected in (['q_proj', 'v_proj'], '.*[qv]_proj', inventory['lora_targets'] + ['model.vision_model.layers.0.self_attn.q_proj']):
            fake = peft_stub(selected)
            with self.subTest(selected=selected), patch.dict(sys.modules, {'peft': fake}), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):
                    configure_lora(base, CONFIG, 'unsafe-checkpoint')
            fake.PeftModel.from_pretrained.assert_not_called()
        good = peft_stub(exact_target_pattern(inventory['lora_targets'])).PeftConfig.from_pretrained()
        validate_adapter_config(good, inventory, CONFIG)
        for key, value in (('r', 16), ('lora_alpha', 32), ('bias', 'all'), ('modules_to_save', ['lm_head']),
                           ('use_dora', True), ('rank_pattern', {'q_proj': 4}), ('peft_type', 'IA3')):
            invalid = copy.copy(good)
            setattr(invalid, key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_adapter_config(invalid, inventory, CONFIG)

    def test_unknown_model_structure_fails_closed(self):
        model = ModelStub()
        model.weights = {name.replace('text_model', 'not_text_model'): p for name, p in model.named_parameters()}
        with self.assertRaisesRegex(ValueError, 'cannot identify'):
            inspect_backbone(model)

    def test_real_train_initialization_rejects_scope_before_optimizer(self):
        from task2_diet_record.train import main
        Path('outputs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir='outputs') as directory:
            root = Path(directory)
            annotations = root / 'raw/annotations'
            annotations.mkdir(parents=True)
            for split in ('train', 'val'):
                (annotations / f'{split}.jsonl').write_text('{}\n', encoding='utf-8')
            model, targets = configured_stub()
            model.print_trainable_parameters = Mock()
            next(p for name, p in model.named_parameters() if 'vision_model' in name).requires_grad = True
            optimizer = Mock()
            torch = SimpleNamespace(manual_seed=Mock(), cuda=SimpleNamespace(is_available=lambda: False),
                                    use_deterministic_algorithms=Mock(), Generator=lambda: SimpleNamespace(manual_seed=lambda seed: None),
                                    optim=SimpleNamespace(AdamW=optimizer))
            dataset = SimpleNamespace(records=[{'dish_id': 'fixture'}])
            argv = ['train', '--data-root', str(root), '--model-path', str(root / 'no-model'), '--output', str(root / 'new-run')]
            modules = {'torch': torch, 'torch.utils': SimpleNamespace(), 'peft': SimpleNamespace(), 'transformers': SimpleNamespace(),
                       'torch.utils.data': SimpleNamespace(DataLoader=Mock(), Subset=Mock())}
            # DietDataset 的 len() 需要真实的协议方法，不能用实例属性模拟。
            class DatasetStub:
                records = dataset.records
                def __len__(self):
                    return 1
            with patch.object(sys, 'argv', argv), patch.dict(sys.modules, modules), patch(
                    'task2_diet_record.train.DietDataset', return_value=DatasetStub()), patch(
                    'task2_diet_record.train.load_backbone', return_value=(model, SimpleNamespace())), patch(
                    'task2_diet_record.train.configure_lora', return_value=(model, targets)), patch(
                    'task2_diet_record.train.SupervisedCollator'), self.assertRaisesRegex(ValueError, 'unexpected trainability'):
                main()
            optimizer.assert_not_called()
            self.assertFalse((root / 'new-run').exists())


if __name__ == '__main__':
    unittest.main()
