# Model Card: Construction Safety VLM

## Model Details

### Basic Information

- **Model Name:** Construction Safety Vision-Language Model (CS-VLM)
- **Version:** 1.0.0
- **Organization:** Academic Research Team
- **License:** MIT
- **Release Date:** 2024-03-10

### Model Description

CS-VLM is a multimodal AI system for construction site safety assessment. It combines:
- Vision-language understanding (Qwen-VL architecture)
- Spatial graph neural networks for relationship modeling
- Retrieval-augmented generation for regulatory compliance

### Architecture

```
Input Image → Vision Encoder → Graph Neural Network → Risk Classifier
                                    ↓
                            RAG Module → Regulation Retrieval
                                    ↓
                            Safety Report (5-tuple output)
```

**Components:**
- **Vision Encoder:** ViT-L/14 (from Qwen-VL)
- **Graph Network:** 4-layer EquivariantGNN (256 hidden dim)
- **RAG Retriever:** BAAI/bge-large-zh embeddings + Faiss index
- **Output:** 5-class risk classification + regulation citations

## Intended Use

### Primary Use Cases

1. **Real-time Safety Monitoring:** Automatic hazard detection in construction sites
2. **Safety Compliance Checking:** Verify adherence to JGJ 80-2016 and related standards
3. **Incident Prevention:** Early warning system for high-risk scenarios
4. **Safety Training:** Educational tool for construction workers

### Out-of-Scope Use Cases

- Non-construction environments
- Medical or safety-critical systems requiring 100% accuracy
- Fully autonomous safety enforcement (human oversight required)

## Training Data

### Data Sources

- **Primary Dataset:** Construction Safety V1 (internal)
  - 10,000 images from construction sites
  - Manual annotations by safety engineers
  - JGJ 80-2016 compliance labels

- **Knowledge Base:**
  - JGJ 80-2016: Safety Technical Code for Operation of Construction at Height
  - JGJ 59-2011: Construction Safety Inspection Standard

### Data Statistics

| Split | Images | Annotations | Scenes |
|-------|--------|-------------|--------|
| Train | 8,000 | 40,000 | 15 |
| Val | 1,000 | 5,000 | 3 |
| Test | 1,000 | 5,000 | 3 |

### Preprocessing

- Image resizing: 224×224 (vision encoder input)
- Normalization: ImageNet statistics
- Data augmentation: Random flip, rotation (±15°)

## Performance

### Accuracy Metrics

| Metric | Value | 95% CI |
|--------|-------|--------|
| Accuracy | 0.92 | [0.90, 0.94] |
| Precision | 0.91 | [0.89, 0.93] |
| Recall | 0.90 | [0.88, 0.92] |
| F1 Score | 0.905 | [0.885, 0.925] |
| AUROC | 0.95 | [0.93, 0.97] |

### Per-Class Performance

| Risk Level | Precision | Recall | F1 |
|------------|-----------|--------|-----|
| None | 0.95 | 0.94 | 0.945 |
| Low | 0.88 | 0.87 | 0.875 |
| Medium | 0.85 | 0.86 | 0.855 |
| High | 0.90 | 0.89 | 0.895 |
| Critical | 0.93 | 0.94 | 0.935 |

### Inference Performance

| Device | Latency (ms) | Throughput (FPS) | Memory (GB) |
|--------|--------------|------------------|-------------|
| RTX 4090 | 45 ± 5 | 22 | 6.5 |
| A100 | 35 ± 3 | 28 | 6.5 |
| Jetson AGX Orin | 120 ± 15 | 8 | 4.2 |
| CPU (16 cores) | 350 ± 50 | 3 | 3.0 |

## Limitations and Biases

### Known Limitations

1. **Lighting Conditions:** Performance degrades in extremely low light (< 10 lux)
2. **Occlusion:** Heavy occlusion (> 70%) may reduce detection accuracy
3. **Camera Angle:** Extreme angles (> 60° from horizontal) not well represented in training
4. **Small Objects:** Objects < 20×20 pixels may be missed

### Potential Biases

- **Geographic:** Training data primarily from Chinese construction sites
- **Seasonal:** Most data collected during spring/summer
- **Scale:** Focus on mid-to-large construction projects

### Mitigation Strategies

- Active learning pipeline for continuous improvement
- Regular bias audits on validation data
- Calibration for different camera systems

## Ethical Considerations

### Safety and Reliability

- **NOT for fully autonomous operation:** Human safety officer must review all alerts
- Fail-safe design: When uncertain, classify as higher risk level
- Regular model retraining with new safety standards

### Privacy

- No personal identification: System detects "person" category only
- Images processed locally (no cloud transmission)
- Configurable data retention policies

### Environmental Impact

- Model training: ~100 GPU-hours (A100)
- Inference energy: ~0.05 kWh per 1000 images
- Carbon offset: Project commits to carbon-neutral operations

## Usage Recommendations

### Deployment Checklist

- [ ] Calibrate for specific camera system
- [ ] Configure safety buffer distances for site
- [ ] Test on representative site conditions
- [ ] Train safety officers on system capabilities/limitations
- [ ] Establish human review workflow
- [ ] Set up monitoring for model drift

### Maintenance

- **Retraining:** Every 6 months or when new regulations released
- **Calibration:** Monthly using site-specific validation set
- **Performance Review:** Weekly accuracy monitoring

## Citation

```bibtex
@article{guo2024construction,
  title={Deep Learning for Construction Safety: A Vision-Language Approach},
  author={Guo, Fei and others},
  journal={Construction Safety Journal},
  year={2024}
}
```

## Contact

- **Questions:** research@example.edu
- **Issues:** https://github.com/your-org/construction-safety-vlm/issues
- **Contributions:** Welcome via pull requests

## Changelog

### v1.0.0 (2024-03-10)
- Initial release
- 5-class risk assessment
- RAG-based regulation retrieval
- Support for 4 edge devices

### Roadmap

- **v1.1:** Multi-camera tracking integration
- **v1.2:** Video stream processing
- **v2.0:** Multi-language support (English, Spanish)
