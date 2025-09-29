"""
Code Status table module.

This module provides the CodeStatus class for handling patient code status data,
including DNR, DNAR, Full Code, and other resuscitation preferences.
"""

from typing import Optional, Dict
import pandas as pd
from .base_table import BaseTable
import duckdb


class CodeStatus(BaseTable):
    """
    Code status table wrapper inheriting from BaseTable.

    This class handles patient code status data including DNR, DNAR, DNR/DNI,
    Full Code, and other resuscitation preferences while leveraging the common
    functionality provided by BaseTable.

    The code status represents a patient's documented wishes regarding
    resuscitation and life-sustaining interventions.
    """

    def __init__(
            self,
            data_directory: str = None,
            filetype: str = None,
            timezone: str = "UTC",
            output_directory: Optional[str] = None,
            data: Optional[pd.DataFrame] = None
    ):
        """
        Initialize the code status table.

        Parameters
        ----------
        data_directory : str, optional
            Path to the directory containing data files. If None and data is provided,
            defaults to current directory.
        filetype : str, optional
            Type of data file (csv, parquet, etc.). If None and data is provided,
            defaults to 'parquet'.
        timezone : str, default="UTC"
            Timezone for datetime columns.
        output_directory : str, optional
            Directory for saving output files and logs.
        data : pd.DataFrame, optional
            Pre-loaded DataFrame to use instead of loading from file. Supports
            backward compatibility with direct DataFrame initialization.

        Notes
        -----
        The class supports two initialization patterns:
        1. Loading from file: provide data_directory and filetype
        2. Direct DataFrame: provide data parameter (legacy support)
        """
        # For backward compatibility, handle the old signature
        if data_directory is None and filetype is None and data is not None:
            data_directory = "."
            filetype = "parquet"

        super().__init__(
            data_directory=data_directory,
            filetype=filetype,
            timezone=timezone,
            output_directory=output_directory,
            data=data
        )

    @property
    def _acceptable_code_status_categories(self) -> set:
        """
        Get acceptable code status categories from schema.

        Returns
        -------
        set
            Set of valid code status categories.
        """
        if not self.schema:
            return set()

        code_status_col = next(
            (col for col in self.schema.get('columns', [])
             if col.get('name') == 'code_status_category'),
            {}
        )
        return set(code_status_col.get('permissible_values', []))

    def get_status_transitions(
            self,
            patient_id: Optional[str] = None
    ) -> pd.DataFrame:
        """Get code status transitions for patients."""
        if self.df is None:
            raise ValueError("No data loaded")

        df = self.df.copy()

        if patient_id:
            df = df[df['patient_id'] == patient_id]

        if df.empty:
            return pd.DataFrame()

        df = df.sort_values(['patient_id', 'start_dttm'])

        query = """
        SELECT 
            *,
            LEAD(code_status_category) OVER (
                PARTITION BY patient_id 
                ORDER BY start_dttm
            ) as next_status,
            LEAD(start_dttm) OVER (
                PARTITION BY patient_id 
                ORDER BY start_dttm
            ) - start_dttm as time_to_next_change,
            CASE 
                WHEN code_status_category IN ('DNR', 'DNAR', 'DNR/DNI', 'DNAR/DNI', 'AND')
                THEN TRUE
                ELSE FALSE
            END as is_restrictive
        FROM df
        ORDER BY patient_id, start_dttm
        """

        result = duckdb.sql(query).to_df()
        result['is_restriction'] = (
                (~result['is_restrictive']) &
                (result['next_status'].isin(['DNR', 'DNAR', 'DNR/DNI', 'DNAR/DNI', 'AND']))
        )

        return result

    def get_status_summary(self) -> pd.DataFrame:
        """Get summary statistics of code status distribution."""
        if self.df is None:
            raise ValueError("No data loaded")

        df = self.df

        query = """
        SELECT 
            code_status_category,
            COUNT(*) as count,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) as percentage,
            COUNT(DISTINCT patient_id) as unique_patients
        FROM df
        WHERE code_status_category IS NOT NULL
        GROUP BY code_status_category
        ORDER BY count DESC
        """

        return duckdb.sql(query).to_df()

    def get_time_in_status(
            self,
            patient_id: Optional[str] = None
    ) -> pd.DataFrame:
        """Calculate time spent in each code status."""
        if self.df is None:
            raise ValueError("No data loaded")

        df = self.df.copy()

        if patient_id:
            df = df[df['patient_id'] == patient_id]

        if df.empty:
            return pd.DataFrame()

        query = """
        SELECT 
            patient_id,
            code_status_category,
            start_dttm,
            LEAD(start_dttm) OVER (
                PARTITION BY patient_id 
                ORDER BY start_dttm
            ) as end_dttm,
            LEAD(start_dttm) OVER (
                PARTITION BY patient_id 
                ORDER BY start_dttm
            ) - start_dttm as duration
        FROM df
        ORDER BY patient_id, start_dttm
        """

        return duckdb.sql(query).to_df()

    def identify_late_restrictions(
            self,
            threshold_hours: float = 24.0
    ) -> pd.DataFrame:
        """Identify patients where restrictive status was set late."""
        if self.df is None:
            raise ValueError("No data loaded")

        df = self.df.copy()

        # Get first status for each patient
        first_status = df.sort_values('start_dttm').groupby('patient_id').first().reset_index()
        first_status = first_status[['patient_id', 'start_dttm', 'code_status_category']]
        first_status.columns = ['patient_id', 'first_status_dttm', 'initial_status']

        # Get first restrictive status
        restrictive = df[df['code_status_category'].isin(['DNR', 'DNAR', 'DNR/DNI', 'DNAR/DNI', 'AND'])]
        first_restriction = restrictive.sort_values('start_dttm').groupby('patient_id').first().reset_index()
        first_restriction = first_restriction[['patient_id', 'start_dttm', 'code_status_category']]
        first_restriction.columns = ['patient_id', 'first_restriction_dttm', 'restriction_type']

        # Merge and calculate
        result = first_status.merge(first_restriction, on='patient_id', how='inner')
        result['hours_to_restriction'] = (
                                                 result['first_restriction_dttm'] - result['first_status_dttm']
                                         ).dt.total_seconds() / 3600

        result = result[result['hours_to_restriction'] > threshold_hours]

        return result.sort_values('hours_to_restriction', ascending=False)