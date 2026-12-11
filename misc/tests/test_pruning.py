"""Offline checks for VGG compaction and the executable notebook sweep cells."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pruning import prune_vgg_channels, vgg_layer_summary


class SmallVGG(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, 3, padding=1), nn.ReLU(),
            nn.Conv2d(6, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 10, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((2, 2))
        self.classifier = nn.Sequential(
            nn.Linear(40, 12), nn.ReLU(), nn.Dropout(),
            nn.Linear(12, 8), nn.ReLU(), nn.Dropout(), nn.Linear(8, 3),
        )

    def forward(self, images):
        return self.classifier(self.avgpool(self.features(images)).flatten(1))


class CompactionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_joint_masks_match_compact_outputs_and_preserve_original(self):
        torch.manual_seed(9)
        base = SmallVGG().train()
        before = {name: value.clone() for name, value in base.state_dict().items()}
        images = torch.randn(2, 3, 16, 16)
        for features, classifier in ((None, [0, 3]), (None, []), ([5], []), ([0, 2], [3]), ([], [0, 3])):
            with self.subTest(features=features, classifier=classifier):
                compact, masked = prune_vgg_channels(base, .5, features, classifier, return_reference=True)
                with torch.no_grad():
                    torch.testing.assert_close(compact(images), masked(images), rtol=1e-5, atol=1e-6)
                self.assertEqual(compact.classifier[-1].out_features, 3)
                self.assertEqual(compact.classifier[0].in_features, compact.features[5].out_channels * 4)
        self.assertTrue(base.training)
        for name, value in base.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_zero_ratio_and_invalid_selections(self):
        base = SmallVGG().eval()
        compact = prune_vgg_channels(base, 0, classifier_indices=[0, 3])
        self.assertEqual(vgg_layer_summary(base), vgg_layer_summary(compact))
        for name, value in base.state_dict().items():
            torch.testing.assert_close(value, compact.state_dict()[name], rtol=0, atol=0)
        for ratio in (float('nan'), -0.1, 1, .99):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                prune_vgg_channels(base, ratio)
        with self.assertRaises(ValueError):
            prune_vgg_channels(base, .5, classifier_indices=[6])
        with self.assertRaises(ValueError):
            prune_vgg_channels(base, .5, feature_indices=[1])

    def test_final_convolution_retains_matching_flatten_blocks(self):
        base = SmallVGG()
        with torch.no_grad():
            for index in range(10):
                base.features[5].weight[index].fill_(index + 1)
        compact = prune_vgg_channels(base, .5, [5])
        # Largest five original channels correspond to the final 20 columns.
        torch.testing.assert_close(compact.classifier[0].weight, base.classifier[0].weight[:, 20:])
        self.assertEqual(compact.features[5].out_channels, 5)


class NotebookSweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cells = json.loads((Path(__file__).resolve().parents[1] / 'prune_model.ipynb').read_text())['cells']

    def run_sweep(self, output_dir, *, evaluate=False, epochs=0, classifier_only=False):
        model = SmallVGG().eval()
        namespace = dict(torch=torch, nn=nn, model=model, MODEL_PATH='synthetic',
                         experiment_classes=['0', '1', '2'],
                         experiment_config=dict(dataset='fake', data_root='/missing', image_size=16,
                                                batch_size=2, accumulation_steps=8, seed=0,
                                                momentum=.9, weight_decay=1e-4))
        dataset = TensorDataset(torch.randn(13, 3, 16, 16), torch.arange(13) % 3)
        selected = []

        def record_candidate(*args, **kwargs):
            candidate = prune_vgg_channels(*args, **kwargs)
            selected.append((candidate, {k: v.clone() for k, v in candidate.state_dict().items()}))
            return candidate

        with contextlib.redirect_stdout(io.StringIO()):
            exec(''.join(self.cells[10]['source']), namespace)
            namespace.update(SWEEP_RATIOS=[0, .5], SWEEP_OUTPUT_DIR=Path(output_dir),
                             SWEEP_EVALUATE=evaluate, FINETUNE_EPOCHS=epochs,
                             FINETUNE_MAX_BATCHES=3, VALIDATION_MAX_BATCHES=2,
                             VALIDATE_EVERY=2, FINETUNE_CLASSIFIER_ONLY=classifier_only)
            with patch('pruning.prune_vgg_channels', side_effect=record_candidate), \
                 patch('vgg16_model_train.build_datasets', return_value=(dataset, dataset, ['0', '1', '2'])) as builder, \
                 patch('pruning_data.build_hf_imagenet_data', side_effect=AssertionError('HF access not expected')):
                exec(''.join(self.cells[11]['source']), namespace)
            self.assertEqual(builder.call_count, int(evaluate or epochs > 0))
        return namespace, selected

    def test_ciphertext_mode_needs_no_data_and_exports_he_for_all_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace, _ = self.run_sweep(directory)
            self.assertIsNone(namespace['sweep_baseline'])
            self.assertEqual(namespace['sweep_results'][1]['evaluation_stage'], 'architecture_only')
            self.assertIsNone(namespace['sweep_results'][1]['top1'])
            with contextlib.redirect_stdout(io.StringIO()):
                exec(''.join(self.cells[13]['source']), namespace)
            report = json.loads((Path(directory) / 'he_summary.json').read_text())
            baseline = report['reports']['baseline']['ciphertexts_per_inference']['transmitted_ciphertexts']
            zero = report['reports']['trial_1']['ciphertexts_per_inference']['transmitted_ciphertexts']
            pruned = report['reports']['trial_2']['ciphertexts_per_inference']['transmitted_ciphertexts']
            self.assertEqual(baseline, zero)
            self.assertLess(pruned, baseline)
            layers = report['reports']['trial_2']['layers']
            self.assertEqual(layers['classifier.0']['input_shape'][-1], 20)

    def test_capped_recovery_flushes_gradients_and_always_validates_last_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace, selected = self.run_sweep(directory, evaluate=True, epochs=3, classifier_only=True)
            self.assertEqual(namespace['sweep_baseline']['samples'], 4)
            for row, (candidate, before) in zip(namespace['sweep_results'], selected):
                self.assertEqual(row['train_samples'], 18)
                self.assertEqual(row['validation_samples'], 4)
                self.assertIsNone(row['history'][0]['val'])
                self.assertEqual(row['history'][-1]['val']['samples'], 4)
                self.assertEqual(row['evaluation_stage'], 'finetuned')
                for key, value in candidate.features.state_dict().items():
                    torch.testing.assert_close(value, before['features.' + key], rtol=0, atol=0)
                self.assertFalse(torch.equal(candidate.classifier[-1].bias, before['classifier.6.bias']))
            report = json.loads((Path(directory) / 'results.json').read_text())
            self.assertEqual(report['settings']['feature_indices'], [0, 2, 5])

    def test_training_can_skip_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace, _ = self.run_sweep(directory, epochs=1)
            row = namespace['sweep_results'][1]
            self.assertEqual(row['evaluation_stage'], 'finetuned_unvalidated')
            self.assertEqual(row['train_samples'], 6)
            self.assertIsNone(row['finetuned_top1'])


if __name__ == '__main__':
    unittest.main()
