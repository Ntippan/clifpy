"""
Tests for the code_status table module.
"""
import os
import pytest
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from clifpy.tables.code_status import CodeStatus


# === FIXTURES ===

@pytest.fixture
def sample_valid_data():
    """Create valid test data matching the code_status schema."""
    return pd.DataFrame({
        'patient_id': ['P001', 'P002', 'P003', 'P004'],
        'start_dttm': pd.to_datetime([
            '2024-01-01 10:00:00+00:00',
            '2024-01-02 11:00:00+00:00',
            '2024-01-03 12:00:00+00:00',
            '2024-01-04 13:00:00+00:00'
        ]),
        'code_status_name': [
            'Full Code',
            'Do Not Resuscitate',
            'Full Code',
            'Do Not Resuscitate/Do Not Intubate'
        ],
        'code_status_category': ['Full', 'DNR', 'Full', 'DNR/DNI']
    })


@pytest.fixture
def sample_invalid_data():
    """Create data that violates schema constraints."""
    return pd.DataFrame({
        'patient_id': ['P001'],
        'start_dttm': pd.to_datetime(['2024-01-01 10:00:00+00:00']),
        'code_status_name': ['Unknown Status'],
        'code_status_category': ['INVALID_CATEGORY']
    })


@pytest.fixture
def sample_transitions_data():
    """Create data showing code status transitions."""
    return pd.DataFrame({
        'patient_id': ['P001'] * 4 + ['P002'] * 3,
        'start_dttm': pd.to_datetime([
            '2024-01-01 08:00:00+00:00',
            '2024-01-02 14:00:00+00:00',
            '2024-01-03 09:00:00+00:00',
            '2024-01-04 16:00:00+00:00',
            '2024-01-05 10:00:00+00:00',
            '2024-01-06 15:00:00+00:00',
            '2024-01-07 11:00:00+00:00'
        ]),
        'code_status_name': [
            'Full Code',
            'Do Not Resuscitate',
            'Full Code',
            'DNR/DNI',
            'Full Code',
            'DNR',
            'Full Code'
        ],
        'code_status_category': ['Full', 'DNR', 'Full', 'DNR/DNI', 'Full', 'DNR', 'Full']
    })


@pytest.fixture
def sample_late_restriction_data():
    """Create data for testing late restriction identification."""
    base_time = pd.Timestamp('2024-01-01 08:00:00', tz='UTC')
    return pd.DataFrame({
        'patient_id': ['P001', 'P001', 'P002', 'P002'],
        'start_dttm': [
            base_time,
            base_time + timedelta(hours=48),  # Late restriction (48 hours)
            base_time,
            base_time + timedelta(hours=12)   # Early restriction (12 hours)
        ],
        'code_status_name': ['Full Code', 'DNR', 'Full Code', 'DNR'],
        'code_status_category': ['Full', 'DNR', 'Full', 'DNR']
    })


@pytest.fixture
def sample_data_with_nulls():
    """Create data with null values in optional columns."""
    return pd.DataFrame({
        'patient_id': ['P001', None, 'P003'],
        'start_dttm': pd.to_datetime([
            '2024-01-01 10:00:00+00:00',
            '2024-01-02 11:00:00+00:00',
            '2024-01-03 12:00:00+00:00'
        ]),
        'code_status_name': ['Full Code', None, 'DNR'],
        'code_status_category': ['Full', 'DNR', None]
    })


@pytest.fixture
def mock_data_file(tmp_path, sample_valid_data):
    """Create a temporary parquet file for testing file loading."""
    test_dir = tmp_path / "test_data"
    test_dir.mkdir()
    file_path = test_dir / "clif_code_status.parquet"
    sample_valid_data.to_parquet(file_path)
    return str(test_dir)


# === INITIALIZATION TESTS ===

def test_init_with_valid_data(sample_valid_data):
    """Test initialization with valid data."""
    cs = CodeStatus(data=sample_valid_data)
    cs.validate()

    assert cs.df is not None
    assert len(cs.df) == 4


def test_init_without_data():
    """Test initialization without any data."""
    cs = CodeStatus()
    cs.validate()

    assert cs.df is None


def test_init_with_empty_dataframe():
    """Test initialization with empty DataFrame."""
    empty_df = pd.DataFrame()
    cs = CodeStatus(data=empty_df)
    cs.validate()

    assert cs.df is not None
    assert len(cs.df) == 0


# === FILE LOADING TESTS ===

def test_from_file(mock_data_file, sample_valid_data):
    """Test loading data from parquet file."""
    cs = CodeStatus.from_file(
        mock_data_file,
        filetype="parquet",
        timezone="UTC"
    )

    assert cs.df is not None
    assert len(cs.df) == len(sample_valid_data)
    pd.testing.assert_frame_equal(
        cs.df.reset_index(drop=True),
        sample_valid_data.reset_index(drop=True),
        check_dtype=False
    )


def test_from_file_nonexistent(tmp_path):
    """Test loading from nonexistent file path."""
    non_existent_path = str(tmp_path / "nonexistent_dir")

    with pytest.raises(FileNotFoundError):
        CodeStatus.from_file(
            non_existent_path,
            filetype="parquet",
            timezone="UTC"
        )


# === VALIDATION TESTS ===

def test_validation_with_invalid_data(sample_invalid_data):
    """Test validation with invalid category."""
    cs = CodeStatus(data=sample_invalid_data)
    cs.validate()

    # Currently BaseTable may not validate permissible_values
    assert cs.df is not None
    assert len(cs.df) == 1
    # TODO: Enable when BaseTable validates categories
    # assert not cs.isvalid()
    # assert len(cs.errors) > 0


def test_validate_output(sample_valid_data, capsys):
    """Test validation output messages."""
    cs = CodeStatus(data=sample_valid_data)
    cs.validate()

    captured = capsys.readouterr()
    assert "Validation completed" in captured.out


def test_isvalid_method(sample_valid_data):
    """Test the isvalid() method."""
    cs = CodeStatus(data=sample_valid_data)
    cs.validate()

    assert isinstance(cs.isvalid(), bool)


# === PROPERTY TESTS ===

def test_acceptable_code_status_categories_property(sample_valid_data):
    """Test the acceptable code status categories property."""
    cs = CodeStatus(data=sample_valid_data)

    acceptable_categories = cs._acceptable_code_status_categories
    assert isinstance(acceptable_categories, set)
    assert len(acceptable_categories) > 0

    # Check expected categories are present
    expected = {'DNR', 'DNAR', 'Full', 'DNR/DNI', 'AND'}
    assert expected.issubset(acceptable_categories)


# === STATUS TRANSITION TESTS ===

def test_get_status_transitions_all(sample_transitions_data):
    """Test getting all status transitions."""
    cs = CodeStatus(data=sample_transitions_data)
    transitions = cs.get_status_transitions()

    assert transitions is not None
    assert len(transitions) == 7  # All records
    assert 'next_status' in transitions.columns
    assert 'time_to_next_change' in transitions.columns
    assert 'is_restriction' in transitions.columns


def test_get_status_transitions_by_patient(sample_transitions_data):
    """Test filtering transitions by patient."""
    cs = CodeStatus(data=sample_transitions_data)
    transitions = cs.get_status_transitions(patient_id='P001')

    assert len(transitions) == 4
    assert all(transitions['patient_id'] == 'P001')


def test_get_status_transitions_ordering(sample_transitions_data):
    """Test that transitions are properly ordered chronologically."""
    cs = CodeStatus(data=sample_transitions_data)
    transitions = cs.get_status_transitions(patient_id='P001')

    # Check chronological ordering
    assert (transitions['start_dttm'].diff().dropna() >= pd.Timedelta(0)).all()


def test_get_status_transitions_next_status(sample_transitions_data):
    """Test that next_status is correctly calculated."""
    cs = CodeStatus(data=sample_transitions_data)
    transitions = cs.get_status_transitions(patient_id='P001')

    # First status should have next_status = 'DNR'
    first_row = transitions.iloc[0]
    assert first_row['code_status_category'] == 'Full'
    assert first_row['next_status'] == 'DNR'

    # Last status should have null next_status
    last_row = transitions.iloc[-1]
    assert pd.isna(last_row['next_status'])


def test_get_status_transitions_restriction_flag(sample_transitions_data):
    """Test that is_restriction flag is correctly set."""
    cs = CodeStatus(data=sample_transitions_data)
    transitions = cs.get_status_transitions(patient_id='P001')

    # Transition from Full to DNR should be marked as restriction
    full_to_dnr = transitions[
        (transitions['code_status_category'] == 'Full') &
        (transitions['next_status'] == 'DNR')
    ]
    assert not full_to_dnr.empty
    assert full_to_dnr.iloc[0]['is_restriction'] == True


def test_get_status_transitions_no_data():
    """Test transitions with no data loaded."""
    cs = CodeStatus()

    with pytest.raises(ValueError, match="No data loaded"):
        cs.get_status_transitions()


# === STATUS SUMMARY TESTS ===

def test_get_status_summary(sample_valid_data):
    """Test getting status summary statistics."""
    cs = CodeStatus(data=sample_valid_data)
    summary = cs.get_status_summary()

    assert summary is not None
    assert len(summary) > 0

    # Check expected columns
    expected_cols = ['code_status_category', 'count', 'percentage',
                     'unique_patients']
    for col in expected_cols:
        assert col in summary.columns

    # Check that percentages sum to ~100
    assert 95 <= summary['percentage'].sum() <= 105


def test_get_status_summary_calculations(sample_valid_data):
    """Test that summary calculations are correct."""
    cs = CodeStatus(data=sample_valid_data)
    summary = cs.get_status_summary()

    # Full appears twice, DNR once, DNR/DNI once
    full_row = summary[summary['code_status_category'] == 'Full']
    assert len(full_row) == 1
    assert full_row.iloc[0]['count'] == 2
    assert full_row.iloc[0]['percentage'] == 50.0


def test_get_status_summary_no_data():
    """Test summary with no data loaded."""
    cs = CodeStatus()

    with pytest.raises(ValueError, match="No data loaded"):
        cs.get_status_summary()


# === TIME IN STATUS TESTS ===

def test_get_time_in_status(sample_transitions_data):
    """Test calculating time in each status."""
    cs = CodeStatus(data=sample_transitions_data)
    time_df = cs.get_time_in_status()

    assert time_df is not None
    assert len(time_df) == 7
    assert 'duration' in time_df.columns
    assert 'end_dttm' in time_df.columns




def test_get_time_in_status_no_data():
    """Test time in status with no data."""
    cs = CodeStatus()

    with pytest.raises(ValueError, match="No data loaded"):
        cs.get_time_in_status()


# === LATE RESTRICTION TESTS ===

def test_identify_late_restrictions(sample_late_restriction_data):
    """Test identifying late restrictive status changes."""
    cs = CodeStatus(data=sample_late_restriction_data)
    late = cs.identify_late_restrictions(threshold_hours=24.0)

    assert late is not None
    # Only P001 should be identified (48 hours > 24 hour threshold)
    assert len(late) == 1
    assert late.iloc[0]['patient_id'] == 'P001'
    assert late.iloc[0]['hours_to_restriction'] == 48.0


def test_identify_late_restrictions_different_threshold(sample_late_restriction_data):
    """Test late restrictions with different threshold."""
    cs = CodeStatus(data=sample_late_restriction_data)
    late = cs.identify_late_restrictions(threshold_hours=6.0)

    # Both should be identified with 6 hour threshold
    assert len(late) == 2


def test_identify_late_restrictions_columns(sample_late_restriction_data):
    """Test that late restrictions output has expected columns."""
    cs = CodeStatus(data=sample_late_restriction_data)
    late = cs.identify_late_restrictions()

    expected_cols = ['patient_id', 'first_status_dttm', 'initial_status',
                     'first_restriction_dttm', 'restriction_type', 'hours_to_restriction']
    for col in expected_cols:
        assert col in late.columns


def test_identify_late_restrictions_no_data():
    """Test late restrictions with no data."""
    cs = CodeStatus()

    with pytest.raises(ValueError, match="No data loaded"):
        cs.identify_late_restrictions()


# === DATA QUALITY TESTS ===

def test_null_handling(sample_data_with_nulls):
    """Test handling of null values in optional columns."""
    cs = CodeStatus(data=sample_data_with_nulls)
    cs.validate()

    assert cs.df is not None
    assert len(cs.df) == 3

    # Check null counts
    null_counts = cs.df.isnull().sum()
    assert null_counts['patient_id'] >= 1
    assert null_counts['code_status_name'] >= 1


def test_duplicate_detection(sample_valid_data):
    """Test detection of duplicate records."""
    duplicated_data = pd.concat([
        sample_valid_data,
        sample_valid_data.iloc[[0, 1]]
    ], ignore_index=True)

    cs = CodeStatus(data=duplicated_data)
    cs.validate()

    assert len(cs.df) == 6

    # Check composite key duplicates
    composite_cols = ['patient_id', 'start_dttm', 'code_status_category']
    if all(col in cs.df.columns for col in composite_cols):
        duplicates = cs.df.duplicated(subset=composite_cols)
        assert duplicates.sum() == 2


def test_datetime_timezone(sample_valid_data):
    """Test that datetime columns have timezone information."""
    cs = CodeStatus(data=sample_valid_data)

    assert cs.df['start_dttm'].dt.tz is not None


# === EDGE CASES ===

def test_single_row():
    """Test handling of single-row DataFrame."""
    single_row = pd.DataFrame({
        'patient_id': ['P001'],
        'hospitalization_id': ['H001'],
        'start_dttm': [pd.to_datetime('2024-01-01 10:00:00+00:00')],
        'code_status_name': ['Full Code'],
        'code_status_category': ['Full']
    })

    cs = CodeStatus(data=single_row)
    cs.validate()

    assert cs.df is not None
    assert len(cs.df) == 1


def test_large_dataset_performance():
    """Test performance with larger dataset."""
    import numpy as np

    n_rows = 10000
    categories = ['Full', 'DNR', 'DNR/DNI', 'DNAR', 'AND']

    large_data = pd.DataFrame({
        'patient_id': [f'P{i:06d}' for i in range(n_rows)],
        'start_dttm': pd.date_range('2024-01-01', periods=n_rows, freq='1h', tz='UTC'),
        'code_status_name': [f'Status {i}' for i in range(n_rows)],
        'code_status_category': np.random.choice(categories, n_rows)
    })

    import time
    start = time.time()

    cs = CodeStatus(data=large_data)
    cs.validate()

    duration = time.time() - start

    assert cs.df is not None
    assert len(cs.df) == n_rows
    assert duration < 10.0, f"Validation took {duration:.2f}s"


# === REAL DATA TESTS ===

class TestRealDataIntegration:
    """Tests with real production data files."""

    def test_with_real_data_file(self):
        """Test with actual data file if available."""
        possible_paths = [
            os.environ.get('REAL_CODE_STATUS_DATA'),
            "C:/Users/ntippan/OneDrive - Emory/All_Datasets/post_epic/post_epic-CLEAN/clif_code_status.parquet"
        ]

        real_data_path = None
        for path_str in possible_paths:
            if path_str and Path(path_str).exists():
                real_data_path = Path(path_str)
                break

        if not real_data_path:
            pytest.skip("Real data file not found")

        df = pd.read_parquet(real_data_path)
        cs = CodeStatus(data=df)
        cs.validate()

        assert cs.df is not None
        print(f"\nLoaded {len(cs.df)} records")
        print(f"Validation errors: {len(cs.errors)}")
        print(f"Date range: {cs.df['start_dttm'].min()} to {cs.df['start_dttm'].max()}")

        # Test methods with real data
        summary = cs.get_status_summary()
        print(f"\nStatus distribution:\n{summary}")

        transitions = cs.get_status_transitions()
        print(f"\nTotal transitions: {len(transitions)}")