# Student Academic Performance Analysis

**Codomax Digital Solutions – Data Science Internship | Task 1**

## 1. Project Overview

**Student Academic Performance Analysis** is an end-to-end Python Data Science application that loads student examination records from CSV, validates and cleans the dataset, computes student-level and class-level academic metrics, derives automated text insights, generates five Matplotlib visualizations, and compiles a structured performance report.

## 2. Problem Statement

Educational institutions and instructors often review raw subject mark sheets manually, making it slow and error-prone to identify struggling students, detect subject-level weaknesses, verify passing criteria across all subjects, and summarize class trends. This project automates that workflow cleanly from raw CSV data to actionable visual and textual reporting.

## 3. Project Objectives

- Inspect raw student academic data (shape, columns, data types, and summary statistics).
- Detect and handle missing marks, duplicate records, and out-of-range scores (`0–100`).
- Calculate total marks, average, percentage, letter grade, and pass/fail status for each student.
- Identify top-performing and lowest-performing students, strongest and weakest subjects, and students needing academic support (with proper tie handling).
- Produce clear, publication-ready charts and an automated text report in `outputs/`.

## 4. Technologies Used

- **Python 3**
- **NumPy** – Numerical array calculations, mean/sum operations, and vectorized conditions
- **Pandas** – CSV loading, data cleaning, tabular manipulation, and aggregation
- **Matplotlib** – Automated generation of high-resolution PNG visualizations
- **VS Code** – Development and execution environment

## 5. Features

- Automated dataset inspection (`head()`, `shape`, `columns`, `info()`, `describe()`).
- Non-destructive data cleaning on a DataFrame copy (preserving the original `data/students.csv`).
- Missing value detection, duplicate record removal, and `0–100` mark range validation.
- Automated student scoring (`Total`, `Average`, `Percentage`, `Grade`, `Status`).
- Dynamic tie-aware insights covering top/bottom students, subject benchmarks, pass/fail percentages, and academic support analysis.
- Five high-resolution Matplotlib charts (`300 DPI`) and a formatted text report saved automatically to `outputs/`.
- Graceful handling of missing files, empty datasets, invalid CSVs, and empty result groups (terminating with a non-zero exit code on failure).

## 6. Dataset Description

The input dataset at `data/students.csv` contains **10 student records** across **6 columns** with marks scored from `0` to `100`:

| Column | Description | Data Type |
| :--- | :--- | :--- |
| `Student_ID` | Unique identifier for each student (`S001`–`S010`) | String (`object`) |
| `Name` | Full name of the student | String (`object`) |
| `Maths` | Marks in Mathematics (`0–100`) | Integer (`int64`) |
| `Science` | Marks in Science (`0–100`) | Integer (`int64`) |
| `English` | Marks in English (`0–100`) | Integer (`int64`) |
| `Computer` | Marks in Computer Science (`0–100`) | Integer (`int64`) |

## 7. Project Structure

```text
Student-Academic-Performance-Analysis/
│
├── data/
│   └── students.csv
│
├── outputs/
│   ├── student_average.png
│   ├── subject_average.png
│   ├── grade_distribution.png
│   ├── performance_comparison.png
│   ├── pass_fail_analysis.png
│   └── performance_report.txt
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 8. Installation Instructions

1. **Clone the repository**

   ```bash
   git clone <repository-url>
   cd Student-Academic-Performance-Analysis
   ```

2. **Create and activate a virtual environment** *(recommended)*

   On Windows (PowerShell):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   On macOS / Linux:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install required dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   *(Dependencies listed in `requirements.txt`: `numpy`, `pandas`, `matplotlib`.)*

## 9. Execution Instructions

### Running from Terminal

```bash
python main.py
```

### Running in VS Code

1. Open the `Student-Academic-Performance-Analysis` folder in **VS Code** (`File -> Open Folder...`).
2. Select your Python interpreter (`Ctrl+Shift+P` → **Python: Select Interpreter**) matching the environment where `numpy`, `pandas`, and `matplotlib` are installed.
3. Open `main.py` and click the **Run Python File** (`▶`) button in the top-right editor toolbar, or open the VS Code integrated terminal (`` Ctrl+` ``) and run `python main.py`.

## 10. Methodologies

### Data Cleaning Methodology
- Works on a copy of the loaded DataFrame (`df.copy()`), keeping `data/students.csv` untouched.
- Coerces subject mark columns with `pd.to_numeric(..., errors="coerce")` so invalid non-numeric values are caught as missing (`NaN`).
- Reports missing counts per column and total missing values using `isnull().sum()`.
- Detects exact duplicate student records (`duplicated(keep="first")`) and removes them prior to imputation so duplicates do not skew subject averages.
- Checks whether all non-missing subject marks lie within `0–100`, converting any out-of-range marks (`< 0` or `> 100`) to `NaN` so they do not affect downstream calculations or charts.
- Replaces missing and invalidated numerical marks with the corresponding valid subject average (`np.nanmean(...)` rounded to 2 decimal places).

### Grade Calculation Methodology
Each student's `Total` is summed across all four subjects (`400` maximum marks), `Average` is the mean across the four subjects, and `Percentage` is `(Total / 400) * 100`. Grades are assigned from `Average`:

| Average Marks | Grade |
| :--- | :---: |
| `90 – 100` | `A+` |
| `80 – 89` (`>= 80`) | `A` |
| `70 – 79` (`>= 70`) | `B` |
| `60 – 69` (`>= 60`) | `C` |
| `50 – 59` (`>= 50`) | `D` |
| Below `50` | `F` |

### Pass and Fail Calculation Methodology
A student is marked **`Pass`** only if they score **at least `40` marks in every individual subject** (`Maths`, `Science`, `English`, and `Computer`). Scoring below `40` in any single subject results in **`Fail`**, regardless of overall average.

### Performance Insight Methodology
- **Top & Lowest Students**: Determined from maximum and minimum `Average` scores with full tie handling.
- **Subject Benchmarks**: Subject-wise class averages identify both the best-performing and weakest-performing subjects (including ties).
- **Academic Improvement Analysis**: Tracks students with `Average < 50`, students with `Status == "Fail"`, and their combined union separately—without assuming low average and `Fail` status are identical.
- **Dynamic Text Insights**: Generates summary sentences directly from computed metrics.

## 11. Visualizations & Expected Outputs

Running `python main.py` creates the `outputs/` folder (if missing) and writes six files:

1. `outputs/student_average.png` – Vertical bar chart of each student's average marks with value labels and a dashed class-average reference line.
2. `outputs/subject_average.png` – Bar chart of subject-wise averages highlighting the highest-performing (green) and lowest-performing (red) subjects.
3. `outputs/grade_distribution.png` – Pie chart with percentage breakdown and a full legend across all grade categories (`A+` through `F`), safely handling grades with zero students.
4. `outputs/performance_comparison.png` – Grouped bar chart comparing `Maths`, `Science`, `English`, and `Computer` marks side by side for every student.
5. `outputs/pass_fail_analysis.png` – Bar chart comparing `Pass` and `Fail` student counts alongside percentages.
6. `outputs/performance_report.txt` – Structured text report summarizing dataset overview, subject averages, student performance table, top/lowest students, grade distribution, pass/fail rates, improvement candidates, insights, and conclusion.

## 12. Verified Project Results

Verified execution of `python main.py` on the 10-student dataset produced the following results:

- **Dataset Validation**: `10` records loaded, `0` missing values, `0` duplicate records, all marks within `0–100`.
- **Class Average**: `72.42` (Highest: `92.25`, Lowest: `43.75`).
- **Top-Performing Student**: `Diya Patel` (`S002`) — Total `369`, Average `92.25`, Grade `A+`.
- **Lowest-Performing Student**: `Aditya Rao` (`S009`) — Total `175`, Average `43.75`, Grade `F`.
- **Subject-Wise Averages**:
  - `English`: `74.50` *(Best-Performing Subject)*
  - `Computer`: `73.50`
  - `Maths`: `70.90`
  - `Science`: `70.80` *(Weakest-Performing Subject)*
- **Pass / Fail Breakdown**: `9` Passed (`90.00%`), `1` Failed (`10.00%`).
- **Grade Distribution**: `A+`: `2` (`20.0%`), `A`: `3` (`30.0%`), `B`: `1` (`10.0%`), `C`: `1` (`10.0%`), `D`: `2` (`20.0%`), `F`: `1` (`10.0%`).
- **Students Needing Support**: `Aditya Rao` (`S009`, Average `43.75`, Grade `F`, Status `Fail`).

## 13. Learning Outcomes

- Structuring a modular, beginner-friendly Python Data Science project using `pathlib`, NumPy, Pandas, and Matplotlib.
- Implementing defensive data validation and non-destructive cleaning pipelines.
- Applying vectorized calculations, conditional logic (`np.where`), and tie-aware aggregations.
- Designing clear, non-overlapping Matplotlib charts and automated text reports.

## 14. Future Improvements

- Support loading external CSV files via command-line arguments (`argparse`).
- Export the evaluated performance table to a cleaned/scored CSV or Excel summary.
- Add multi-term or semester trend tracking to monitor student progress over time.
- Add automated `pytest` unit tests covering edge cases such as ties, missing marks, and zero-count grade distributions.
