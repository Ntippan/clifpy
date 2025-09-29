from typing import Optional, Dict, Tuple, Union, Set
import pandas as pd
from .base_table import BaseTable
import duckdb


class MicrobiologyNonculture(BaseTable):
    """
    Microbiology non-culture table wrapper inheriting from BaseTable.

    This class handles microbiology non-culture data and validations
    while leveraging the common functionality provided by BaseTable.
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
        Initialize the MicrobiologyNonculture table.

        This class handles microbiology non-culture test data, including validation,
        organism categorization, and result standardization capabilities.

        Parameters
        ----------
        data_directory : str, optional
            Path to the directory containing data files. If None and data is provided,
            defaults to current directory.
        filetype : str, optional
            Type of data file (csv, parquet, etc.). If None and data is provided,
            defaults to 'parquet'.
        timezone : str, default="UTC"
            Timezone for datetime columns. Used for proper timestamp handling.
        output_directory : str, optional
            Directory for saving output files and logs. If not specified, outputs
            are saved to the current working directory.
        data : pd.DataFrame, optional
            Pre-loaded DataFrame to use instead of loading from file. Supports
            backward compatibility with direct DataFrame initialization.

        Notes
        -----
        The class supports two initialization patterns:
        1. Loading from file: provide data_directory and filetype
        2. Direct DataFrame: provide data parameter (legacy support)

        Upon initialization, the class loads microbiology schema data including
        organism category-to-group mappings from the YAML schema.
        """
        # For backward compatibility, handle the old signature
        if data_directory is None and filetype is None and data is not None:
            # Old signature: microbiology_nonculture(data)
            # Use dummy values for required parameters
            data_directory = "."
            filetype = "parquet"

        # Load microbiology mappings
        self._organism_category_to_group = None
        self._fluid_category_mappings = None
        self._method_category_mappings = None
        self._result_category_mappings = None

        super().__init__(
            data_directory=data_directory,
            filetype=filetype,
            timezone=timezone,
            output_directory=output_directory,
            data=data
        )

        # Load microbiology-specific schema data
        self._load_microbiology_schema_data()

    def _load_microbiology_schema_data(self):
        """
        Load microbiology-specific schema data from the YAML configuration.

        This method extracts microbiology mappings from the loaded schema,
        which are used for organism classification, fluid categorization,
        method standardization, and result interpretation.

        The mappings define relationships between:
        - Organism categories and their broader taxonomic groups
        - Fluid names and standardized fluid categories
        - Method names and standardized method categories
        - Result names and standardized result categories

        The method is called automatically during initialization after the base
        schema is loaded.
        """
        if self.schema:
            self._organism_category_to_group = self.schema.get('organism_category_to_group_mapping', {})
            self._fluid_category_mappings = self.schema.get('fluid_category_mappings', {})
            self._method_category_mappings = self.schema.get('method_category_mappings', {})
            self._result_category_mappings = self.schema.get('result_category_mappings', {})

    @property
    def organism_category_to_group_mapping(self) -> Dict[str, str]:
        """
        Get the organism category to group mapping from the schema.

        Returns
        -------
        Dict[str, str]
            A dictionary mapping organism categories to their taxonomic groups.
            Returns a copy to prevent external modification of the internal mapping.
            Returns an empty dict if no mappings are loaded.

        Examples
        --------
        >>> mnc = MicrobiologyNonculture(data)
        >>> mappings = mnc.organism_category_to_group_mapping
        >>> mappings['neisseria_sp']
        'bacteria'
        """
        return self._organism_category_to_group.copy() if self._organism_category_to_group else {}

    @property
    def fluid_category_mappings(self) -> Dict[str, str]:
        """
        Get the fluid category mappings from the schema.

        Returns
        -------
        Dict[str, str]
            A dictionary mapping fluid names to standardized fluid categories.
            Returns a copy to prevent external modification.
        """
        return self._fluid_category_mappings.copy() if self._fluid_category_mappings else {}

    @property
    def method_category_mappings(self) -> Dict[str, str]:
        """
        Get the method category mappings from the schema.

        Returns
        -------
        Dict[str, str]
            A dictionary mapping method names to standardized method categories.
            Returns a copy to prevent external modification.
        """
        return self._method_category_mappings.copy() if self._method_category_mappings else {}

    @property
    def result_category_mappings(self) -> Dict[str, str]:
        """
        Get the result category mappings from the schema.

        Returns
        -------
        Dict[str, str]
            A dictionary mapping result names to standardized result categories.
            Returns a copy to prevent external modification.
        """
        return self._result_category_mappings.copy() if self._result_category_mappings else {}

    @property
    def _acceptable_organism_categories(self) -> Set[str]:
        """
        Generate the set of acceptable organism categories from the schema.

        Returns
        -------
        Set[str]
            A set containing all acceptable organism categories as defined in the schema.
        """
        if not self.schema:
            return set()

        # Get organism categories from schema permissible values
        organism_column = next(
            (col for col in self.schema.get('columns', [])
             if col.get('name') == 'organism_category'),
            {}
        )
        return set(organism_column.get('permissible_values', []))

    @property
    def _acceptable_result_categories(self) -> Set[str]:
        """
        Generate the set of acceptable result categories from the schema.

        Returns
        -------
        Set[str]
            A set containing all acceptable result categories as defined in the schema.
        """
        if not self.schema:
            return set()

        # Get result categories from schema permissible values
        result_column = next(
            (col for col in self.schema.get('columns', [])
             if col.get('name') == 'result_category'),
            {}
        )
        return set(result_column.get('permissible_values', []))

    def _normalize_organism_names(
            self, micro_df: Optional[pd.DataFrame] = None
    ) -> Tuple[pd.DataFrame, Union[Dict, bool]]:
        """
        Standardize organism names to consistent, categorized patterns.

        This method normalizes organism names by mapping them to standardized
        organism categories. It identifies any organisms that don't match
        acceptable categories.

        Parameters
        ----------
        micro_df : pd.DataFrame, optional
            DataFrame containing an 'organism_category' column to standardize.
            If None, uses self.df. Must not be None if self.df is also None.

        Returns
        -------
        Tuple[pd.DataFrame, Union[Dict, bool]]
            A tuple containing:
            - DataFrame with validated organism categories
            - Either:
                - False if all organisms are acceptable
                - Dict mapping unrecognized organism categories to their occurrence counts

        Raises
        ------
        ValueError
            If both micro_df parameter and self.df are None.
        """
        if micro_df is None:
            micro_df = self.df
        if micro_df is None:
            raise ValueError("No data provided")

        # Make a copy to avoid SettingWithCopyWarning
        micro_df = micro_df.copy()

        # Find any rows with unrecognized organism categories
        if 'organism_category' in micro_df.columns:
            mask = ~micro_df['organism_category'].isin(self._acceptable_organism_categories)
            unrecognized: pd.DataFrame = micro_df[mask]

            if not unrecognized.empty:
                unrecognized_organism_counts = unrecognized.value_counts('organism_category').to_dict()
                self.logger.warning(
                    f"The following organism categories are not recognized: {unrecognized_organism_counts}")
                return micro_df, unrecognized_organism_counts

        return micro_df, False

    def _normalize_result_categories(
            self, micro_df: Optional[pd.DataFrame] = None
    ) -> Tuple[pd.DataFrame, Union[Dict, bool]]:
        """
        Standardize result categories to consistent patterns.

        This method normalizes result categories by validating them against
        acceptable categories and identifying any unrecognized results.

        Parameters
        ----------
        micro_df : pd.DataFrame, optional
            DataFrame containing a 'result_category' column to standardize.
            If None, uses self.df. Must not be None if self.df is also None.

        Returns
        -------
        Tuple[pd.DataFrame, Union[Dict, bool]]
            A tuple containing:
            - DataFrame with validated result categories
            - Either:
                - False if all results are acceptable
                - Dict mapping unrecognized result categories to their occurrence counts
        """
        if micro_df is None:
            micro_df = self.df
        if micro_df is None:
            raise ValueError("No data provided")

        # Make a copy to avoid SettingWithCopyWarning
        micro_df = micro_df.copy()

        # Find any rows with unrecognized result categories
        if 'result_category' in micro_df.columns:
            mask = ~micro_df['result_category'].isin(self._acceptable_result_categories)
            unrecognized: pd.DataFrame = micro_df[mask]

            if not unrecognized.empty:
                unrecognized_result_counts = unrecognized.value_counts('result_category').to_dict()
                self.logger.warning(f"The following result categories are not recognized: {unrecognized_result_counts}")
                return micro_df, unrecognized_result_counts

        return micro_df, False

    def standardize_test_results(self, micro_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Standardize microbiology test results for consistent analysis.

        This method standardizes organism categories, result categories,
        and adds organism group mappings for broader taxonomic analysis.

        Parameters
        ----------
        micro_df : pd.DataFrame, optional
            DataFrame containing microbiology non-culture data. If None, uses self.df.
            Expected columns:
            - organism_category: Organism category (validated against schema)
            - result_category: Result category (validated against schema)
            - Other columns are preserved

        Returns
        -------
        pd.DataFrame
            Original micro_df with additional standardization columns:
            - organism_group: Taxonomic group mapping for organism_category
            - standardized_result: Standardized result interpretation
            - Additional validation flags if applicable

        Raises
        ------
        ValueError
            If micro_df is None and self.df is also None.

        Warnings
        --------
        Logs warnings for unrecognized organism or result categories.

        Examples
        --------
        >>> micro = pd.DataFrame({
        ...     'organism_category': ['neisseria_sp', 'herpes_simplex_virus'],
        ...     'result_category': ['detected', 'not detected']
        ... })
        >>> result = mnc.standardize_test_results(micro)
        >>> result['organism_group'].tolist()
        ['bacteria', 'virus']
        """
        if micro_df is None:
            micro_df = self.df
        if micro_df is None:
            raise ValueError("No data provided")

        # Validate organism categories
        micro_df, organism_issues = self._normalize_organism_names(micro_df)
        if organism_issues:
            self.logger.warning(f"Organism validation issues found: {organism_issues}")

        # Validate result categories
        micro_df, result_issues = self._normalize_result_categories(micro_df)
        if result_issues:
            self.logger.warning(f"Result validation issues found: {result_issues}")

        # Add organism group mapping using SQL
        organism_mapping_str = ', '.join([
            f"('{k}', '{v}')" for k, v in self.organism_category_to_group_mapping.items()
        ])

        if organism_mapping_str:
            query = f"""
            WITH organism_mappings AS (
                SELECT * FROM VALUES {organism_mapping_str} AS t(organism_category, organism_group)
            )
            SELECT m.*
                , COALESCE(om.organism_group, 'unknown') as organism_group
                , CASE 
                    WHEN m.result_category IN ('detected', 'positive') THEN 'positive'
                    WHEN m.result_category IN ('not detected', 'negative') THEN 'negative'
                    WHEN m.result_category IN ('indeterminate', 'invalid') THEN 'inconclusive'
                    ELSE m.result_category 
                  END as standardized_result
            FROM micro_df m
            LEFT JOIN organism_mappings om 
                ON m.organism_category = om.organism_category
            """
        else:
            # Fallback if no mappings available
            query = """
            SELECT *
                , 'unknown' as organism_group
                , CASE 
                    WHEN result_category IN ('detected', 'positive') THEN 'positive'
                    WHEN result_category IN ('not detected', 'negative') THEN 'negative'
                    WHEN result_category IN ('indeterminate', 'invalid') THEN 'inconclusive'
                    ELSE result_category 
                  END as standardized_result
            FROM micro_df
            """

        return duckdb.sql(query).to_df()

    def get_test_summary_by_organism_group(self, micro_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Generate summary statistics of test results by organism group.

        Parameters
        ----------
        micro_df : pd.DataFrame, optional
            DataFrame containing microbiology data. If None, uses self.df.

        Returns
        -------
        pd.DataFrame
            Summary statistics with columns:
            - organism_group: Taxonomic group
            - total_tests: Total number of tests
            - positive_tests: Number of positive/detected results
            - negative_tests: Number of negative/not detected results
            - positive_rate: Percentage of positive tests
        """
        if micro_df is None:
            micro_df = self.df
        if micro_df is None:
            raise ValueError("No data provided")

        # First standardize the results
        standardized_df = self.standardize_test_results(micro_df)

        query = """
        SELECT 
            organism_group,
            COUNT(*) as total_tests,
            SUM(CASE WHEN standardized_result = 'positive' THEN 1 ELSE 0 END) as positive_tests,
            SUM(CASE WHEN standardized_result = 'negative' THEN 1 ELSE 0 END) as negative_tests,
            ROUND(
                100.0 * SUM(CASE WHEN standardized_result = 'positive' THEN 1 ELSE 0 END) / COUNT(*), 
                2
            ) as positive_rate
        FROM standardized_df
        WHERE organism_group IS NOT NULL
        GROUP BY organism_group
        ORDER BY total_tests DESC
        """

        return duckdb.sql(query).to_df()