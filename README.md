# spategan-era5-precipitation-downscaling
Deep learning framework for high-resolution precipitation downscaling using multi-variable ERA5 climate data, spatiotemporal feature extraction, and GAN-based modeling.
numpy>=1.24
xarray>=2023.1
netCDF4>=1.6
scipy>=1.10
matplotlib>=3.7
torch>=2.

<img width="1536" height="1024" alt="SpateGAN-ERA5_ Climate Downscaling Pipeline" src="https://github.com/user-attachments/assets/ddfd40cb-40fe-44e6-b77b-58a71d831b42" />

# SpateGAN-ERA5 2026
### Climate Precipitation Downscaling with Generative Adversarial Networks

SpateGAN-ERA5 is a deep learning framework designed for high-resolution precipitation downscaling using multi-variable ERA5 climate data and a GAN-based architecture.

## 1. Installation and Setup

Create and activate a Conda environment:

```bash
conda create -n spategan python=3.11 -y
conda activate spategan
```

Install the required dependencies:

```bash
pip install -r requirements_spategan_2026.txt
```

**Requirements:** Python 3.11, PyTorch, xarray, NumPy, SciPy, Matplotlib, and netCDF4.

## 2. Data Organization

Organize the input files as follows:

```text
SpateGAN-ERA5-2026/
│
├── data/
│   ├── ERA5_2026.nc
│   └── GPM_2026.nc
│
├── spategan_era5_2026_research.py
├── requirements_spategan_2026.txt
└── README.md
```

### Input Data

- **ERA5:** Multi-variable climate predictors.
- **GPM:** Reference precipitation dataset.

The default ERA5 input variables are:

| Variable | Description |
|---|---|
| `tp` | Total precipitation |
| `t2m` | 2-meter temperature |
| `d2m` | 2-meter dewpoint temperature |
| `u10` | 10-meter eastward wind component |
| `v10` | 10-meter northward wind component |
| `msl` | Mean sea-level pressure |

**Important:** The first variable in `--era5_vars` must be precipitation (`tp`). The variable names must match those available in the NetCDF files. Dewpoint temperature (`d2m`) is not the same as relative humidity.

Before training, verify:
- Spatial coordinates and grid alignment.
- Temporal frequency and timestamp matching.
- Precipitation units and accumulation periods.
- Missing values and valid spatial masks.

## 3. Running the Model

Run the following command from the project root:

```bash
python spategan_era5_2026_research.py \
  --era5 data/ERA5_2026.nc \
  --reference data/GPM_2026.nc \
  --era5_vars tp t2m d2m u10 v10 msl \
  --reference_var precipitation \
  --year 2026 \
  --epochs 100 \
  --batch_size 4 \
  --sequence_length 5 \
  --patch_size 64
```

### Main Configuration Parameters

| Parameter | Default | Description |
|---|---:|---|
| `epochs` | 100 | Maximum training epochs |
| `batch_size` | 4 | Training batch size |
| `sequence_length` | 5 | Number of temporal input steps |
| `patch_size` | 64 | Spatial training patch size |
| `year` | 2026 | Target year |
| `reference_var` | precipitation | Reference precipitation variable |

The sequence length must be a positive odd number.

## 4. Model Architecture

The framework consists of the following components:

1. **ERA5 Multi-variable Input:** Precipitation, temperature, dewpoint, wind, and pressure.
2. **Spatiotemporal Feature Extraction:** 3D CNN-based temporal and spatial feature learning.
3. **Multi-scale Residual Generator:** Spatial upsampling with residual blocks and attention.
4. **PatchGAN Discriminator:** Adversarial learning for spatial realism.
5. **Physical and Reconstruction Losses:** Adversarial, L1 reconstruction, gradient, and extreme-precipitation weighted losses.

## 5. Output Structure

The model saves its results under:

```text
outputs/
└── spategan_era5_2026/
    │
    ├── best_checkpoint.pt
    ├── training_history.json
    ├── normalization_statistics.json
    ├── run_config.json
    ├── evaluation_report.json
    │
    ├── validation_predictions.nc
    ├── test_predictions.nc
    │
    ├── validation_map_1.png
    ├── validation_map_2.png
    ├── validation_map_3.png
    │
    ├── test_map_1.png
    ├── test_map_2.png
    └── test_map_3.png
```

### Output Description

- `best_checkpoint.pt`: Best model checkpoint based on validation loss.
- `training_history.json`: Training and validation history.
- `normalization_statistics.json`: Normalization parameters.
- `run_config.json`: Model and experiment configuration.
- `evaluation_report.json`: Validation and test evaluation metrics.
- `validation_predictions.nc`: Downscaled validation precipitation.
- `test_predictions.nc`: Downscaled test precipitation.
- `*_map_*.png`: Spatial comparisons between reference, bilinear baseline, and model predictions.

## 6. Evaluation Metrics

The framework evaluates predictions against the reference dataset using:

- RMSE
- MAE
- Bias
- Fractions Skill Score (FSS)

A bilinear interpolation baseline is also evaluated for comparison.

Model improvements should only be claimed when independent test results demonstrate better performance and the results are supported by appropriate validation.

## 7. Testing and Verification

The following checks should be completed and documented before describing the implementation as tested:

- [ ] Python syntax verification.
- [ ] Synthetic NetCDF data loading test.
- [ ] One-epoch training smoke test.
- [ ] Validation and test prediction generation.
- [ ] NetCDF output verification.
- [ ] Evaluation metric calculation.
- [ ] Model checkpoint saving and loading.

**Testing note:** Synthetic tests verify software execution and basic pipeline functionality. They do not establish scientific accuracy, generalization, or superiority over existing precipitation downscaling methods.

## 8. Scientific Considerations

ERA5 and GPM datasets may differ in spatial resolution, temporal frequency, measurement characteristics, and precipitation accumulation periods.

Therefore, careful preprocessing and validation are essential before interpreting model performance.

The reference dataset should not automatically be considered error-free ground truth.

---

**Project:** SpateGAN-ERA5 2026  
**Framework:** PyTorch  
**Input Data:** ERA5  
**Reference Data:** GPM  
**Primary Task:** High-resolution precipitation downscaling
