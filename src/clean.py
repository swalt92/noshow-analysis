import pandas as pd
import numpy as np

def load_data(filepath: str) -> pd.DataFrame:
    """Load raw data from CSV and return a DataFrame."""
    df = pd.read_csv(filepath)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns.")
    return df

def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix column naming issues:
    - Correct typo: Hipertension -> Hypertension
    - Fix misleading name: No-show -> Showed_Up
    - Standardize Handcap -> Handicap
    """
    df = df.rename(columns={
        'Hipertension': 'Hypertension',
        'No-show': 'Showed_Up',
        'Handcap': 'Handicap'
    })
    return df

def fix_age(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows with biologically impossible age values (Age < 0).
    Only a handful of rows affected out of 110k — dropping is safe.
    Imputation would be inappropriate as these are likely data entry errors.
    """
    invalid = df[df['Age'] < 0].shape[0]
    df = df[df['Age'] >= 0].copy()
    print(f"Removed {invalid} rows with invalid age values.")
    return df

def fix_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse ScheduledDay and AppointmentDay to datetime.
    Engineers WaitDays feature (days between scheduling and appointment).
    Extracts month from both dates for seasonality analysis.
    Flags and removes rows where appointment precedes scheduling (impossible).
    """
    df['ScheduledDay'] = pd.to_datetime(df['ScheduledDay'], errors='coerce')
    df['AppointmentDay'] = pd.to_datetime(df['AppointmentDay'], errors='coerce')

    # Audit NaT values created during parsing
    for col in ['ScheduledDay', 'AppointmentDay']:
        nat_count = df[col].isnull().sum()
        print(f"{col} NaT values after parsing: {nat_count}")

    # Feature engineering
    df['WaitDays'] = (df['AppointmentDay'] - df['ScheduledDay']).dt.days
    df['ScheduledMonth'] = df['ScheduledDay'].dt.month
    df['AppointmentMonth'] = df['AppointmentDay'].dt.month
    df['AppointmentDayOfWeek'] = df['AppointmentDay'].dt.day_name()

    # Drop impossible scheduling rows
    invalid_dates = df[df['WaitDays'] < 0].shape[0]
    df = df[df['WaitDays'] >= 0].copy()
    print(f"Removed {invalid_dates} rows where appointment preceded scheduling.")

    return df

def fix_patient_id(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cast PatientId and AppointmentID to string to preserve leading zeros
    and prevent numeric issues. PatientId requires float -> int -> string
    due to upstream null promotion by pandas.
    """
    df['PatientId'] = df['PatientId'].astype(int).astype(str)
    df['AppointmentID'] = df['AppointmentID'].astype(int).astype(str)
    print(f"PatientId dtype: {df['PatientId'].dtype}, AppointmentID dtype: {df['AppointmentID'].dtype}")
    return df

def fix_no_show(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts Showed_Up values to binary.
    Original column used double-negative logic: 'Yes' meant patient did NOT show.
    Flipped to: 1 = showed up, 0 = did not show up.
    """
    df['Showed_Up'] = df['Showed_Up'].map({'Yes': 0, 'No': 1})
    print(f"Showed_Up value counts after mapping:\n{df['Showed_Up'].value_counts()}")
    return df

def clean_pipeline(filepath: str) -> pd.DataFrame:
    """
    Full cleaning pipeline for the No-Shows dataset.
    Runs all cleaning functions in order and returns a cleaned DataFrame.
    """
    df = load_data(filepath)
    df = rename_columns(df)
    df = fix_patient_id(df)
    df = fix_age(df)
    df = fix_dates(df)
    df = fix_no_show(df)

    print(f"\n✅ Pipeline complete. Final shape: {df.shape}")
    return df

if __name__ == "__main__":
    df_cleaned = clean_pipeline(r'C:\Users\Sean\VSprojects\noshow-analysis\data\raw\KaggleV2-May-2016.csv')
    df_cleaned.to_csv(r'C:\Users\Sean\VSprojects\noshow-analysis\data\cleaned\noshow_cleaned.csv', index=False)
    print("Cleaned data saved to 'data/cleaned/noshow_cleaned.csv'")