import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.feature_selection import VarianceThreshold

def load_data(file) -> pd.DataFrame:
    """Load data from an uploaded file (CSV or Excel)."""
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.name.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file)
        else:
            raise ValueError("Unsupported file format. Please upload CSV or Excel files.")
        return df
    except Exception as e:
        raise Exception(f"Error loading file: {str(e)}")

def get_data_profile(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate a high-level statistical profile of the dataset."""
    profile = {
        'n_rows': df.shape[0],
        'n_cols': df.shape[1],
        'missing_cells': df.isnull().sum().sum(),
        'missing_percentage': (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100,
        'duplicates': df.duplicated().sum(),
        'dtypes': df.dtypes.value_counts().to_dict(),
        'numerical_cols': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_cols': df.select_dtypes(exclude=[np.number]).columns.tolist()
    }
    return profile

def auto_detect_target(df: pd.DataFrame):
    """Automatically detect the most likely target column. Returns None if unsupervised."""
    keywords = ['target', 'label', 'class', 'price', 'sales', 'churn', 'status', 'default', 'outcome', 'output', 'y', 'diagnosis', 'prediction', 'result']
    columns = df.columns.tolist()
    
    # 1. Search for keywords in column names (case insensitive)
    for col in columns:
        # Exact match or substring match for safety
        if col.lower() in keywords or any(kw in col.lower() for kw in keywords if len(kw) > 3):
            return col
            
    # 2. If no clear target is found, assume Unsupervised (Clustering)
    return None

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and preprocess raw data:
    1. Remove duplicates.
    2. Convert object columns to numeric if possible.
    3. Handle missing values (KNN for numerical, Mode for categorical).
    4. Cap extreme outliers using IQR method.
    """
    df_clean = df.copy()
    
    # 1. Drop duplicates
    df_clean = df_clean.drop_duplicates()

    # 2. Aggressive String to Numeric Parsing (Handle special chars like $, %, +, commas)
    for col in df_clean.select_dtypes(include=['object']).columns:
        original_col = df_clean[col].copy()
        
        # Mask out missing values to avoid converting them to literal 'nan' string
        non_null_mask = df_clean[col].notna()
        
        # Strip noise: $, %, +, commas only on non-null values
        df_clean.loc[non_null_mask, col] = df_clean.loc[non_null_mask, col].astype(str).str.replace(r'[$,%+]', '', regex=True)
        
        try:
            # If parsing succeeds for the whole column, it's numeric!
            df_clean[col] = pd.to_numeric(df_clean[col], errors='raise')
        except ValueError:
            # Revert back to original if it contains actual text (like an address)
            df_clean[col] = original_col
            
    # 3. Impute missing values
    # Numerical: KNN Imputation (highly accurate for small data) or Median Imputation (scalable for massive data)
    num_cols = df_clean.select_dtypes(include=[np.number]).columns
    if not num_cols.empty and df_clean[num_cols].isnull().sum().sum() > 0:
        if df_clean.shape[0] > 5000:
            imputer = SimpleImputer(strategy='median')
        else:
            imputer = KNNImputer(n_neighbors=5)
        df_clean[num_cols] = imputer.fit_transform(df_clean[num_cols])
        
    # Categorical: Vectorized Mode Imputation (Massive efficiency improvement over loops)
    cat_cols = df_clean.select_dtypes(exclude=[np.number]).columns
    if not cat_cols.empty and df_clean[cat_cols].isnull().sum().sum() > 0:
        # Get mode for each column. If mode is missing (e.g. all NaNs), fallback to "Unknown"
        modes = df_clean[cat_cols].mode().iloc[0] if not df_clean[cat_cols].mode().empty else pd.Series("Unknown", index=cat_cols)
        df_clean[cat_cols] = df_clean[cat_cols].fillna(modes).fillna("Unknown")

    # 4. Outlier Capping (IQR Method) for Numerical Columns - Fully Vectorized
    if not num_cols.empty:
        Q1 = df_clean[num_cols].quantile(0.05)
        Q3 = df_clean[num_cols].quantile(0.95)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Vectorized clip is significantly faster than np.where in loops
        df_clean[num_cols] = df_clean[num_cols].clip(lower=lower_bound, upper=upper_bound, axis=1)

    return df_clean

def feature_engineering(df: pd.DataFrame, target_col: str = None) -> pd.DataFrame:
    """
    Apply Feature Engineering on cleaned data.
    - Constant feature removal via VarianceThreshold.
    - Dates are converted to Unix epoch timestamps.
    - Highly skewed numericals are log-transformed.
    - Rare categories grouped into 'Other'.
    - Categorical variables are one-hot encoded (ONLY place where new columns are added).
    """
    df_fe = df.copy()
    
    # 1. Variance Thresholding (remove constant features)
    num_cols = df_fe.select_dtypes(include=[np.number]).columns
    if not num_cols.empty:
        var_thres = VarianceThreshold(threshold=0.01) # Very low variance threshold
        var_thres.fit(df_fe[num_cols])
        # Keep columns that have variance
        constant_cols = [col for col in num_cols if col not in num_cols[var_thres.get_support()]]
        if constant_cols:
            df_fe = df_fe.drop(columns=constant_cols)

    # 2. Process Date columns in-place
    for col in df_fe.select_dtypes(include=['object', 'datetime64']).columns:
        try:
            if df_fe[col].dtype == 'object':
                try:
                    dt_col = pd.to_datetime(df_fe[col], format='mixed')
                    if pd.api.types.is_datetime64_any_dtype(dt_col):
                        df_fe[col] = dt_col
                except Exception:
                    pass
            
            if pd.api.types.is_datetime64_any_dtype(df_fe[col]):
                df_fe[col] = df_fe[col].astype('int64') // 10**9 
        except Exception:
            pass

    # 3. Log transform for highly skewed data in-place
    num_cols = df_fe.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df_fe[col].skew() > 3:  # High positive skew
            if df_fe[col].min() > 0:
                df_fe[col] = np.log1p(df_fe[col])

    # 4. Rare Category Grouping & One-Hot Encoding
    cat_cols = df_fe.select_dtypes(exclude=[np.number, 'datetime64']).columns
    if target_col and target_col in cat_cols:
        cat_cols = cat_cols.drop(target_col)
    
    for col in cat_cols:
        # If cardinality is extremely high (> 100), it's likely an ID or free text, drop it
        if df_fe[col].nunique() > 100:
            df_fe = df_fe.drop(columns=[col])
            continue
            
        # Group rare categories (< 5% frequency) into "Other"
        freq = df_fe[col].value_counts(normalize=True)
        rare_cats = freq[freq < 0.05].index
        if len(rare_cats) > 0:
            df_fe[col] = df_fe[col].replace(rare_cats, 'Other')
    
    # Refresh cat_cols after dropping
    cat_cols_to_encode = df_fe.select_dtypes(exclude=[np.number, 'datetime64']).columns
    if target_col and target_col in cat_cols_to_encode:
        cat_cols_to_encode = cat_cols_to_encode.drop(target_col)
    
    if len(cat_cols_to_encode) > 0:
        df_encoded = pd.get_dummies(df_fe[cat_cols_to_encode], drop_first=True)
        df_fe = df_fe.drop(columns=cat_cols_to_encode)
        df_fe = pd.concat([df_fe, df_encoded], axis=1)

    return df_fe
