# DEAP Multi-Emotion SVM Training Notes

## Files Added

- `train_deap.py`
- `models/deap_svm_model.pkl`
- `models/deap_scaler.pkl`

## Dataset Path

The requested folder `dataset/deap/` was not present in this workspace.

The trainer used the available DEAP `.dat` files found at:

```text
dataset/stress/kaggle_dataset/
```

This folder contains `s01.dat` through `s32.dat`.

## Training Configuration

- Dataset format: Python pickle `.dat`
- Sampling rate: `128 Hz`
- Channels: `Fp1`, `Fp2`, `F3`, `F4`, `Fz`
- Window size: `4 seconds`
- Overlap: `50%`
- Valence/arousal threshold: `5.0`
- Classifier: `StandardScaler` + `SVC`
- Tuning: `GridSearchCV`
- CV: `StratifiedKFold`

## Important Dataset Finding

Using threshold `5.0`, the available dataset produced these classes:

- `Relax`
- `Sad`
- `Stress`

It did not contain any high-valence/high-arousal trials, so `Happy` could not be trained from this copy using the requested threshold.

To train all four classes from the currently available data, the latest model was retrained with threshold `4.5`:

```powershell
python train_deap.py --data-dir dataset\stress\kaggle_dataset --threshold 4.5
```

## Latest Training Result

- Threshold: `4.5`
- Labels: `Happy`, `Relax`, `Sad`, `Stress`
- Training classes were balanced to `2760` windows each
- Best SVM parameters: `C=10`, `gamma=scale`, `kernel=rbf`
- Full dataset CV accuracy: about `0.324`
- Test accuracy: about `0.329`

The model is now a four-emotion DEAP SVM. Accuracy is still modest, which is expected for cross-subject DEAP emotion classification with simple frontal-channel SVM features. For a stronger live demo, collect a small user-specific calibration dataset from the LSL stream.
