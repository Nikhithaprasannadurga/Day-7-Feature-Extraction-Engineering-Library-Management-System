# Design Notes

1. **Configuration:** `config/settings.json` stores file paths, target, test fraction, random seed and row limit outside Python source.
2. **Validation:** checks DataFrame type, empty input, maximum row count, required columns and all-null target.
3. **Feature engineering:** extracts calendar components and creates ratios/flags with denominator clipping to avoid division by zero.
4. **Leakage prevention:** post-return fields (`return_date`, `actual_date_gap`) are excluded from predictors.
5. **Preprocessing:** median imputation and scaling for numeric columns; most-frequent imputation and one-hot encoding for categorical columns.
6. **Evaluation:** identical train/test split for baseline and engineered models; reports R-squared and MAE.
7. **Limitations:** synthetic data demonstrates the workflow only. Feature usefulness must be validated on real library data and time-based validation may be preferable for future prediction.
