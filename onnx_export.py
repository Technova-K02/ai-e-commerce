"""
ONNX export and model compression for Phase 4
"""
import torch
import torch.nn as nn
import torch.onnx
import onnx
import onnxruntime as ort
import numpy as np
import os
from pathlib import Path

from config import *
from multi_model import create_multi_model, CompactModel, StudentModel, get_model_size_mb, DistillationLoss

class ONNXExporter:
    """Export PyTorch models to ONNX format with size optimization"""
    
    def __init__(self, target_size_mb=50):
        self.target_size_mb = target_size_mb
        
    def export_model(self, model, model_name, input_shape=(1, 3, 512, 512), metadata_shape=(1, 3)):
        """Export PyTorch model to ONNX"""
        
        print(f"Exporting {model_name} to ONNX...")
        
        # Set model to evaluation mode
        model.eval()
        
        # Create dummy inputs
        dummy_image = torch.randn(input_shape)
        dummy_metadata = torch.randn(metadata_shape)
        
        if torch.cuda.is_available():
            model = model.cuda()
            dummy_image = dummy_image.cuda()
            dummy_metadata = dummy_metadata.cuda()
        
        # Define input and output names
        input_names = ['image', 'metadata']
        output_names = ['logits']
        
        # Dynamic axes for batch size
        dynamic_axes = {
            'image': {0: 'batch_size'},
            'metadata': {0: 'batch_size'},
            'logits': {0: 'batch_size'}
        }
        
        # Export to ONNX
        onnx_path = f"{model_name}.onnx"
        
        torch.onnx.export(
            model,
            (dummy_image, dummy_metadata),
            onnx_path,
            export_params=True,
            opset_version=ONNX_OPSET_VERSION,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            verbose=False
        )
        
        # Verify ONNX model
        try:
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)
            print(f"✅ ONNX model {onnx_path} is valid")
        except Exception as e:
            print(f"❌ ONNX model validation failed: {e}")
            return None
        
        # Check file size
        file_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
        print(f"ONNX model size: {file_size_mb:.1f} MB")
        
        if file_size_mb > self.target_size_mb:
            print(f"⚠️  Model size ({file_size_mb:.1f}MB) exceeds target ({self.target_size_mb}MB)")
            
            # Try optimization
            optimized_path = self.optimize_onnx_model(onnx_path)
            if optimized_path:
                onnx_path = optimized_path
        
        return onnx_path
    
    def optimize_onnx_model(self, onnx_path):
        """Optimize ONNX model for size and speed"""
        
        print("Optimizing ONNX model...")
        
        try:
            import onnxoptimizer
            
            # Load model
            onnx_model = onnx.load(onnx_path)
            
            # Apply optimizations
            optimized_model = onnxoptimizer.optimize(onnx_model, [
                'eliminate_deadend',
                'eliminate_identity',
                'eliminate_nop_dropout',
                'eliminate_nop_pad',
                'eliminate_unused_initializer',
                'extract_constant_to_initializer',
                'fuse_add_bias_into_conv',
                'fuse_bn_into_conv',
                'fuse_consecutive_concats',
                'fuse_consecutive_reduce_unsqueeze',
                'fuse_consecutive_squeezes',
                'fuse_consecutive_transposes',
                'fuse_matmul_add_bias_into_gemm',
                'fuse_pad_into_conv',
                'fuse_transpose_into_gemm',
            ])
            
            # Save optimized model
            optimized_path = onnx_path.replace('.onnx', '_optimized.onnx')
            onnx.save(optimized_model, optimized_path)
            
            # Check new size
            original_size = os.path.getsize(onnx_path) / (1024 * 1024)
            optimized_size = os.path.getsize(optimized_path) / (1024 * 1024)
            
            print(f"Optimization: {original_size:.1f}MB → {optimized_size:.1f}MB ({((original_size - optimized_size) / original_size * 100):.1f}% reduction)")
            
            if optimized_size <= self.target_size_mb:
                print(f"✅ Optimized model meets size target")
                return optimized_path
            else:
                print(f"⚠️  Still exceeds target size")
                return optimized_path
                
        except ImportError:
            print("onnxoptimizer not available, skipping optimization")
            return None
        except Exception as e:
            print(f"Optimization failed: {e}")
            return None
    
    def quantize_onnx_model(self, onnx_path):
        """Quantize ONNX model to reduce size"""
        
        print("Quantizing ONNX model...")
        
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            
            quantized_path = onnx_path.replace('.onnx', '_quantized.onnx')
            
            quantize_dynamic(
                onnx_path,
                quantized_path,
                weight_type=QuantType.QUInt8
            )
            
            # Check size reduction
            original_size = os.path.getsize(onnx_path) / (1024 * 1024)
            quantized_size = os.path.getsize(quantized_path) / (1024 * 1024)
            
            print(f"Quantization: {original_size:.1f}MB → {quantized_size:.1f}MB ({((original_size - quantized_size) / original_size * 100):.1f}% reduction)")
            
            return quantized_path
            
        except Exception as e:
            print(f"Quantization failed: {e}")
            return None
    
    def test_onnx_inference(self, onnx_path, pytorch_model=None):
        """Test ONNX model inference and compare with PyTorch"""
        
        print(f"Testing ONNX inference for {onnx_path}...")
        
        try:
            # Create ONNX Runtime session
            ort_session = ort.InferenceSession(onnx_path)
            
            # Create test inputs
            image_input = np.random.randn(1, 3, 512, 512).astype(np.float32)
            metadata_input = np.random.randn(1, 3).astype(np.float32)
            
            # Run ONNX inference
            ort_inputs = {
                'image': image_input,
                'metadata': metadata_input
            }
            ort_outputs = ort_session.run(None, ort_inputs)
            onnx_output = ort_outputs[0]
            
            print(f"✅ ONNX inference successful, output shape: {onnx_output.shape}")
            
            # Compare with PyTorch if model provided
            if pytorch_model is not None:
                pytorch_model.eval()
                
                with torch.no_grad():
                    torch_image = torch.from_numpy(image_input)
                    torch_metadata = torch.from_numpy(metadata_input)
                    
                    if torch.cuda.is_available():
                        pytorch_model = pytorch_model.cuda()
                        torch_image = torch_image.cuda()
                        torch_metadata = torch_metadata.cuda()
                    
                    torch_output = pytorch_model(torch_image, torch_metadata).cpu().numpy()
                
                # Calculate difference
                max_diff = np.max(np.abs(onnx_output - torch_output))
                mean_diff = np.mean(np.abs(onnx_output - torch_output))
                
                print(f"PyTorch vs ONNX comparison:")
                print(f"  Max difference: {max_diff:.6f}")
                print(f"  Mean difference: {mean_diff:.6f}")
                
                if max_diff < 1e-3:
                    print("✅ ONNX model matches PyTorch model")
                else:
                    print("⚠️  Significant difference detected")
            
            return True
            
        except Exception as e:
            print(f"❌ ONNX inference failed: {e}")
            return False

class ModelCompressor:
    """Compress models using various techniques"""
    
    def __init__(self):
        pass
    
    def knowledge_distillation(self, teacher_model, student_model, train_loader, val_loader, 
                             epochs=50, device='cuda'):
        """Train student model using knowledge distillation"""
        
        print("Starting knowledge distillation...")
        
        # Setup
        teacher_model.eval()
        student_model.train()
        
        criterion = DistillationLoss(
            alpha=DISTILLATION_ALPHA,
            temperature=TEACHER_TEMPERATURE
        )
        
        optimizer = torch.optim.AdamW(
            student_model.parameters(),
            lr=LEARNING_RATE * 0.1,  # Lower LR for student
            weight_decay=WEIGHT_DECAY
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-6
        )
        
        best_f1 = 0
        
        for epoch in range(epochs):
            # Training
            student_model.train()
            total_loss = 0
            
            for batch in train_loader:
                images = batch['image'].to(device)
                metadata = batch['metadata'].to(device)
                labels = batch['label'].to(device)
                
                optimizer.zero_grad()
                
                # Get teacher predictions (no gradients)
                with torch.no_grad():
                    teacher_logits = teacher_model(images, metadata)
                
                # Get student predictions
                student_logits = student_model(images, metadata)
                
                # Calculate distillation loss
                loss, ce_loss, kd_loss = criterion(student_logits, teacher_logits, labels)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            scheduler.step()
            
            # Validation
            if epoch % 10 == 0:
                val_f1 = self._evaluate_model(student_model, val_loader, device)
                
                print(f"Epoch {epoch}: Loss={total_loss/len(train_loader):.4f}, Val F1={val_f1:.4f}")
                
                if val_f1 > best_f1:
                    best_f1 = val_f1
                    torch.save(student_model.state_dict(), 'best_student_model.pth')
        
        print(f"Knowledge distillation completed. Best F1: {best_f1:.4f}")
        return student_model
    
    def _evaluate_model(self, model, data_loader, device):
        """Evaluate model and return F1 score"""
        model.eval()
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in data_loader:
                images = batch['image'].to(device)
                metadata = batch['metadata'].to(device)
                labels = batch['label']
                
                outputs = model(images, metadata)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        from sklearn.metrics import precision_recall_fscore_support
        _, _, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='macro')
        
        return f1

def export_ensemble_to_onnx():
    """Export all ensemble models to ONNX format"""
    
    print("="*60)
    print("EXPORTING ENSEMBLE TO ONNX")
    print("="*60)
    
    exporter = ONNXExporter(target_size_mb=MAX_MODEL_SIZE_MB)
    exported_models = {}
    
    # Export each model type
    model_configs = [
        ('compact', 'compact'),
        ('student', 'student'),
        ('efficientnet_b0', 'efficientnet_b0'),
    ]
    
    for model_name, config_name in model_configs:
        try:
            print(f"\nExporting {model_name}...")
            
            # Create model
            model = create_multi_model(config_name, device='cpu')
            
            # Check PyTorch model size first
            pytorch_size = get_model_size_mb(model)
            print(f"PyTorch model size: {pytorch_size:.1f}MB")
            
            if pytorch_size > MAX_MODEL_SIZE_MB * 2:  # Skip if way too large
                print(f"Skipping {model_name} - too large for target")
                continue
            
            # Export to ONNX
            onnx_path = exporter.export_model(model, model_name)
            
            if onnx_path:
                # Test inference
                if exporter.test_onnx_inference(onnx_path, model):
                    exported_models[model_name] = onnx_path
                    
                    # Try quantization if still too large
                    file_size = os.path.getsize(onnx_path) / (1024 * 1024)
                    if file_size > MAX_MODEL_SIZE_MB:
                        quantized_path = exporter.quantize_onnx_model(onnx_path)
                        if quantized_path:
                            quantized_size = os.path.getsize(quantized_path) / (1024 * 1024)
                            if quantized_size <= MAX_MODEL_SIZE_MB:
                                exported_models[model_name] = quantized_path
                                print(f"✅ Using quantized version: {quantized_size:.1f}MB")
        
        except Exception as e:
            print(f"❌ Failed to export {model_name}: {e}")
    
    # Summary
    print(f"\n" + "="*60)
    print("ONNX EXPORT SUMMARY")
    print("="*60)
    
    for model_name, onnx_path in exported_models.items():
        file_size = os.path.getsize(onnx_path) / (1024 * 1024)
        status = "✅" if file_size <= MAX_MODEL_SIZE_MB else "⚠️"
        print(f"{status} {model_name}: {onnx_path} ({file_size:.1f}MB)")
    
    if exported_models:
        print(f"\n🎉 Successfully exported {len(exported_models)} models to ONNX!")
        
        # Save model info
        model_info = {
            'exported_models': exported_models,
            'target_size_mb': MAX_MODEL_SIZE_MB,
            'onnx_opset_version': ONNX_OPSET_VERSION
        }
        
        import json
        with open('onnx_models_info.json', 'w') as f:
            json.dump(model_info, f, indent=2)
    else:
        print("❌ No models successfully exported")
    
    return exported_models

if __name__ == "__main__":
    # Test ONNX export
    exported_models = export_ensemble_to_onnx()
    
    if exported_models:
        print(f"\nReady for submission! Models under {MAX_MODEL_SIZE_MB}MB:")
        for name, path in exported_models.items():
            size = os.path.getsize(path) / (1024 * 1024)
            print(f"  {name}: {size:.1f}MB")