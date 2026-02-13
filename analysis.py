import pandas as pd
import sys

class IrisAnalysis:
    """
    A class to load, clean, merge, and analyze Iris dataset files.
    用于加载、清理、合并和分析 Iris 数据集文件的类。
    """

    def __init__(self, petal_path, sepal_path):
        """
        Initialize with file paths. / 初始化文件路径。
        """
        self.petal_path = petal_path
        self.sepal_path = sepal_path
        self.df = None
        self.stats = {}

    def load_and_merge_data(self):
        """
        Loads CSVs, merges them on sample_id, cleans data, and creates a unified DataFrame.
        加载 CSV 文件，按 sample_id 合并，清理数据，并创建一个统一的 DataFrame。
        """
        try:
            # Load data / 加载数据
            # index_col=0 handles the unnamed index column present in the raw files
            # index_col=0 处理原始文件中存在的未命名索引列
            df_petal = pd.read_csv(self.petal_path, index_col=0) 
            df_sepal = pd.read_csv(self.sepal_path, index_col=0)

            # Check for required columns / 检查必需的列
            if 'sample_id' not in df_petal.columns or 'sample_id' not in df_sepal.columns:
                raise ValueError("Input files are missing 'sample_id' column. / 输入文件缺少 'sample_id' 列。")

            # Merge DataFrames on sample_id / 按 sample_id 合并 DataFrame
            # We use an inner join to ensure we only analyze samples present in both files
            # 我们使用内连接 (inner join) 确保只分析两个文件中都存在的样本
            self.df = pd.merge(df_petal, df_sepal, on='sample_id', how='inner', suffixes=('', '_drop'))

            # Drop the duplicate species column resulting from the merge
            # 删除合并产生的重复 species 列
            if 'species_drop' in self.df.columns:
                self.df = self.df.drop(columns=['species_drop'])

            # CLEANING: Remove rows with invalid (negative) measurements
            # 数据清理：删除包含无效（负数）测量值的行
            numeric_cols = ['petal_length', 'petal_width', 'sepal_length', 'sepal_width']
            initial_count = len(self.df)
            
            # Keep only rows where all numeric columns are >= 0
            # 只保留所有数值列都 >= 0 的行
            self.df = self.df[(self.df[numeric_cols] >= 0).all(axis=1)]
            
            dropped_count = initial_count - len(self.df)
            
            if dropped_count > 0:
                print(f"Data Cleaning: Dropped {dropped_count} row(s) containing negative measurements.")
                print(f"数据清理：删除了 {dropped_count} 行包含负测量值的数据。")

            print("Data loaded and merged successfully. / 数据加载并合并成功。")
            return self.df

        except FileNotFoundError as e:
            print(f"Error: File not found. / 错误：未找到文件。 {e}")
            sys.exit(1)
        except Exception as e:
            print(f"An unexpected error occurred during loading: {e}")
            print(f"加载过程中发生意外错误：{e}")
            sys.exit(1)

    def calculate_statistics(self):
        """
        Calculates Correlation, Mean, Median, and Std Dev.
        计算相关性、平均值、中位数和标准差。
        """
        if self.df is None:
            print("Error: Data not loaded. / 错误：数据未加载。")
            return

        numeric_cols = ['petal_length', 'petal_width', 'sepal_length', 'sepal_width']

        # 1. Correlation (Overall) / 相关性（整体）
        self.stats['correlation'] = self.df[numeric_cols].corr()

        # 2. Average (Grouped by Species) / 平均值（按物种分组）
        self.stats['mean'] = self.df.groupby('species')[numeric_cols].mean()

        # 3. Median (Grouped by Species) / 中位数（按物种分组）
        self.stats['median'] = self.df.groupby('species')[numeric_cols].median()

        # 4. Standard Deviation (Grouped by Species) / 标准差（按物种分组）
        self.stats['std'] = self.df.groupby('species')[numeric_cols].std()

        return self.stats

    def print_report(self):
        """Prints the calculated statistics to the console. / 将计算出的统计数据打印到控制台。"""
        if not self.stats:
            print("No statistics to report. / 没有统计数据可报告。")
            return

        print("\n" + "="*40)
        print("       IRIS DATASET ANALYSIS REPORT       ")
        print("       Iris 数据集分析报告                 ")
        print("="*40)
        
        print("\n--- 1. Correlation Matrix (All Species / 所有物种的相关性矩阵) ---")
        print(self.stats['correlation'])

        print("\n--- 2. Mean Values (By Species / 按物种的平均值) ---")
        print(self.stats['mean'])

        print("\n--- 3. Median Values (By Species / 按物种的中位数) ---")
        print(self.stats['median'])

        print("\n--- 4. Standard Deviation (By Species / 按物种的标准差) ---")
        print(self.stats['std'])
        print("\n" + "="*40)

if __name__ == "__main__":
    # Initialize the analysis with the provided CSV filenames
    # 使用提供的 CSV 文件名初始化分析
    analyzer = IrisAnalysis('Petal_Data.csv', 'Sepal_Data.csv')
    
    # Execute steps / 执行步骤
    analyzer.load_and_merge_data()
    analyzer.calculate_statistics()
    analyzer.print_report()