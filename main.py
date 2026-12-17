"""Entry point for the Student Academic Performance Analysis project."""

import sys
from pathlib import Path

# Import core data science libraries
import numpy as np
import pandas as pd
import matplotlib

# Use a non-interactive backend so chart PNG files save cleanly without GUI popups
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Project paths and academic evaluation rules
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "students.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
REQUIRED_COLUMNS = ["Student_ID", "Name", "Maths", "Science", "English", "Computer"]
SUBJECT_COLUMNS = ["Maths", "Science", "English", "Computer"]
PASS_MARK = 40
MAX_MARKS_PER_SUBJECT = 100
GRADE_THRESHOLDS = [
    (90, "A+"),
    (80, "A"),
    (70, "B"),
    (60, "C"),
    (50, "D"),
]
GRADE_ORDER = ["A+", "A", "B", "C", "D", "F"]


def print_section(title: str) -> None:
    """Print a formatted section heading in the terminal."""
    print(f"\n=== {title} ===")


def load_student_data(file_path: Path) -> pd.DataFrame:
    """Load and validate student marks from a CSV file into a Pandas DataFrame."""
    if not file_path.exists():
        raise FileNotFoundError(f"CSV file not found at: {file_path}")

    df = pd.read_csv(file_path)
    if df.empty:
        raise ValueError("The loaded dataset is empty.")

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    return df


def display_dataset_overview(df: pd.DataFrame) -> None:
    """Display an initial overview and statistical summary of the dataset."""
    # Show the first 5 records to preview the data
    print_section("First 5 Student Records")
    print(df.head())

    # Show the dimensions (rows and columns) of the dataset
    print_section("Dataset Shape")
    rows, columns = df.shape
    print(f"Rows: {rows}, Columns: {columns} (Shape: {df.shape})")

    # Show all column names
    print_section("Column Names")
    print(df.columns.tolist())

    # Show data types, non-null counts, and memory usage (df.info prints directly)
    print_section("Dataset Information")
    df.info()

    # Show count, mean, std, min, quartiles, and max for numeric columns
    print_section("Statistical Summary")
    print(df.describe())


def check_missing_values(df: pd.DataFrame) -> int:
    """Display missing values per column and return the total missing count."""
    missing_per_column = df.isnull().sum()
    total_missing = int(missing_per_column.sum())

    print_section("Missing Values Check")
    print(missing_per_column)
    print(f"Total missing values: {total_missing}")
    return total_missing


def check_marks_range(df: pd.DataFrame, subjects: list[str]) -> int:
    """Verify whether non-missing subject marks lie within the valid range 0-100."""
    print_section("Marks Range Validation (0-100)")
    total_invalid = 0

    for subject in subjects:
        # Ignore missing values here; missing marks are handled separately
        non_missing = df[subject].dropna()
        out_of_range_mask = np.logical_or(non_missing < 0, non_missing > 100)
        invalid_count = int(np.sum(out_of_range_mask))
        total_invalid += invalid_count

        if invalid_count == 0:
            print(f"{subject}: All marks are within 0-100.")
        else:
            invalid_rows = df.loc[non_missing[out_of_range_mask].index, ["Student_ID", "Name", subject]]
            print(f"{subject}: Found {invalid_count} out-of-range mark(s):")
            print(invalid_rows)

    return total_invalid


def clean_student_data(df: pd.DataFrame) -> pd.DataFrame:
    """Detect and clean missing marks, duplicates, and validate mark ranges."""
    # Work on a copy so the original DataFrame and CSV remain unchanged
    cleaned_df = df.copy()
    original_rows = len(cleaned_df)

    # Convert subject mark columns to numeric, turning invalid text entries into NaN
    for subject in SUBJECT_COLUMNS:
        cleaned_df[subject] = pd.to_numeric(cleaned_df[subject], errors="coerce")

    # 1. Check missing values in every column and display the total
    total_missing_found = check_missing_values(cleaned_df)

    # 2. Identify duplicate student records
    duplicate_mask = cleaned_df.duplicated(keep="first")
    duplicate_count = int(duplicate_mask.sum())
    print_section("Duplicate Records Check")
    if duplicate_count == 0:
        print("No duplicate student records found.")
    else:
        print(f"Found {duplicate_count} duplicate record(s):")
        print(cleaned_df[duplicate_mask])

    # 3. Validate that subject marks fall within 0-100
    invalid_marks_count = check_marks_range(cleaned_df, SUBJECT_COLUMNS)

    # 4. Remove duplicate records first so duplicates do not skew subject averages
    if duplicate_count > 0:
        cleaned_df = cleaned_df.drop_duplicates(keep="first").reset_index(drop=True)

    # 5. Convert invalid out-of-range marks (< 0 or > 100) to NaN before imputation
    handled_invalid_marks = 0
    for subject in SUBJECT_COLUMNS:
        non_missing_mask = cleaned_df[subject].notna()
        out_of_range_mask = non_missing_mask & (
            (cleaned_df[subject] < 0) | (cleaned_df[subject] > 100)
        )
        invalid_in_subject = int(out_of_range_mask.sum())
        if invalid_in_subject > 0:
            cleaned_df.loc[out_of_range_mask, subject] = np.nan
            handled_invalid_marks += invalid_in_subject
            print(
                f"\nConverted {invalid_in_subject} invalid mark(s) (< 0 or > 100) in "
                f"'{subject}' to missing (NaN) for subject-mean imputation."
            )

    # 6. Replace all missing numerical marks (original or invalidated) with valid subject mean
    filled_marks_count = 0
    for subject in SUBJECT_COLUMNS:
        missing_in_subject = int(cleaned_df[subject].isnull().sum())
        if missing_in_subject > 0:
            if cleaned_df[subject].dropna().empty:
                raise ValueError(
                    f"Cannot compute average for '{subject}' because no valid marks remain."
                )
            subject_avg = round(float(np.nanmean(cleaned_df[subject])), 2)
            cleaned_df[subject] = cleaned_df[subject].fillna(subject_avg)
            filled_marks_count += missing_in_subject
            print(
                f"Filled {missing_in_subject} missing/invalid mark(s) in '{subject}' "
                f"with valid subject average ({subject_avg})."
            )

    # Ensure no invalid marks remain after cleaning
    remaining_invalid = int(
        (
            (cleaned_df[SUBJECT_COLUMNS] < 0) | (cleaned_df[SUBJECT_COLUMNS] > 100)
        ).to_numpy().sum()
    )
    if remaining_invalid > 0:
        raise ValueError(
            f"Validation failed: {remaining_invalid} invalid mark(s) remain after cleaning."
        )

    # 7. Display the cleaned dataset
    print_section("Cleaned Dataset")
    print(cleaned_df)

    # 8. Display a final data-cleaning summary
    remaining_missing = int(cleaned_df.isnull().sum().sum())
    print_section("Data Cleaning Summary")
    print(f"Original records                : {original_rows}")
    print(f"Total missing values detected   : {total_missing_found}")
    print(f"Duplicate records removed       : {duplicate_count}")
    print(f"Invalid marks detected (<0/>100): {invalid_marks_count}")
    print(f"Invalid marks handled (imputed) : {handled_invalid_marks}")
    print(f"Total marks imputed (by mean)   : {filled_marks_count}")
    print(f"Remaining missing values        : {remaining_missing}")
    print(f"Final cleaned records           : {len(cleaned_df)}")

    return cleaned_df


def assign_grade(average: float) -> str:
    """Assign a letter grade based on average marks."""
    for min_score, grade in GRADE_THRESHOLDS:
        if average >= min_score:
            return grade
    return "F"


def calculate_student_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate Total, Average, Percentage, Grade, and Pass/Fail Status."""
    # Work on a copy of the cleaned dataset
    performance_df = df.copy()

    # Calculate total and average marks across all four subjects
    subject_scores = performance_df[SUBJECT_COLUMNS]
    performance_df["Total"] = subject_scores.sum(axis=1)
    performance_df["Average"] = np.round(subject_scores.mean(axis=1), 2)

    # Calculate percentage based on total maximum marks across all subjects
    max_total_marks = len(SUBJECT_COLUMNS) * MAX_MARKS_PER_SUBJECT
    performance_df["Percentage"] = np.round(
        (performance_df["Total"] / max_total_marks) * 100, 2
    )

    # Assign letter grades based on each student's average marks
    performance_df["Grade"] = performance_df["Average"].apply(assign_grade)

    # A student passes only if they score at least 40 in every subject
    passed_all_subjects = (subject_scores >= PASS_MARK).all(axis=1)
    performance_df["Status"] = np.where(passed_all_subjects, "Pass", "Fail")

    return performance_df


def display_performance_report(performance_df: pd.DataFrame) -> None:
    """Display the student performance table, class average, and pass/fail counts."""
    print_section("Student Academic Performance Table")
    print(performance_df.to_string(index=False))

    class_average = float(np.mean(performance_df["Average"]))
    passed_count = int((performance_df["Status"] == "Pass").sum())
    failed_count = int((performance_df["Status"] == "Fail").sum())

    print_section("Class Performance Summary")
    print(f"Total Students  : {len(performance_df)}")
    print(f"Class Average   : {class_average:.2f}")
    print(f"Passed Students : {passed_count}")
    print(f"Failed Students : {failed_count}")


def _format_student_records(students_df: pd.DataFrame) -> list[str]:
    """Format student rows into readable summary lines."""
    if students_df.empty:
        return ["None"]

    lines = []
    for _, row in students_df.iterrows():
        lines.append(
            f"{row['Student_ID']} - {row['Name']} "
            f"(Total: {row['Total']:g}, Average: {row['Average']:.2f}, "
            f"Grade: {row['Grade']}, Status: {row['Status']})"
        )
    return lines


def _format_support_records(students_df: pd.DataFrame) -> list[str]:
    """Format students needing academic support with their reason."""
    if students_df.empty:
        return ["None"]

    lines = []
    for _, row in students_df.iterrows():
        reasons = []
        if row["Average"] < 50:
            reasons.append("Average < 50")
        if row["Status"] == "Fail":
            reasons.append("Fail status (< 40 in one or more subjects)")
        reason_text = " & ".join(reasons) if reasons else "Academic review"
        lines.append(
            f"{row['Name']} ({row['Student_ID']}) - "
            f"Average: {row['Average']:.2f}, Grade: {row['Grade']}, "
            f"Status: {row['Status']} [{reason_text}]"
        )
    return lines


def generate_performance_insights(performance_df: pd.DataFrame) -> dict:
    """Analyze the performance table and display dynamic academic insights."""
    if performance_df.empty:
        raise ValueError("Cannot generate insights from an empty performance dataset.")

    # Identify top-performing and lowest-performing students (handling ties)
    highest_avg = float(performance_df["Average"].max())
    lowest_avg = float(performance_df["Average"].min())
    top_students_df = performance_df[np.isclose(performance_df["Average"], highest_avg)]
    lowest_students_df = performance_df[np.isclose(performance_df["Average"], lowest_avg)]

    # Calculate class average for each subject and detect best/weakest subjects
    subject_averages = {
        subject: round(float(np.mean(performance_df[subject])), 2)
        for subject in SUBJECT_COLUMNS
    }
    best_subject_avg = max(subject_averages.values())
    weakest_subject_avg = min(subject_averages.values())
    best_subjects = [
        subj for subj, avg in subject_averages.items() if np.isclose(avg, best_subject_avg)
    ]
    weakest_subjects = [
        subj for subj, avg in subject_averages.items() if np.isclose(avg, weakest_subject_avg)
    ]

    # Analyze students needing support without equating low average with Fail status
    low_average_df = performance_df[performance_df["Average"] < 50]
    failed_students_df = performance_df[performance_df["Status"] == "Fail"]
    support_mask = (performance_df["Average"] < 50) | (performance_df["Status"] == "Fail")
    support_needed_df = performance_df[support_mask]

    # Calculate overall class metrics and grade counts
    total_students = len(performance_df)
    class_average = round(float(np.mean(performance_df["Average"])), 2)
    passed_count = int((performance_df["Status"] == "Pass").sum())
    failed_count = int((performance_df["Status"] == "Fail").sum())
    pass_percentage = round((passed_count / total_students) * 100, 2)
    fail_percentage = round((failed_count / total_students) * 100, 2)
    grade_counts = (
        performance_df["Grade"].value_counts().reindex(GRADE_ORDER, fill_value=0).to_dict()
    )

    # Build dynamic natural-language insights from actual calculations
    top_names = ", ".join(
        f"{row['Name']} ({row['Student_ID']})" for _, row in top_students_df.iterrows()
    )
    low_names = ", ".join(
        f"{row['Name']} ({row['Student_ID']})" for _, row in lowest_students_df.iterrows()
    )
    best_subj_label = ", ".join(best_subjects)
    weak_subj_label = ", ".join(weakest_subjects)

    text_insights = [
        (
            f"The class performed best in {best_subj_label} with an average score of "
            f"{best_subject_avg:.2f}."
        ),
        (
            f"{weak_subj_label} had the lowest class average ({weakest_subject_avg:.2f}) "
            "and needs additional attention."
        ),
        (
            f"Top-performing student(s): {top_names} with an average of "
            f"{highest_avg:.2f} (Grade {top_students_df.iloc[0]['Grade']})."
        ),
        (
            f"Lowest-performing student(s): {low_names} with an average of "
            f"{lowest_avg:.2f} (Grade {lowest_students_df.iloc[0]['Grade']})."
        ),
        (
            f"Overall pass rate is {pass_percentage:.2f}% ({passed_count} of {total_students} "
            f"students passed; {failed_count} failed, {fail_percentage:.2f}%)."
        ),
    ]

    if support_needed_df.empty:
        text_insights.append(
            "All students achieved at least 50 average and passed every subject; "
            "no student requires immediate academic intervention."
        )
    else:
        support_names = ", ".join(support_needed_df["Name"].tolist())
        text_insights.append(
            f"{len(support_needed_df)} student(s) require additional academic support "
            f"(Average < 50 or Fail status): {support_names}."
        )

    # Display structured Step 5 insights in the terminal
    print_section("Step 5: Advanced Performance Insights")

    print("\n--- Top-Performing Student(s) ---")
    for line in _format_student_records(top_students_df):
        print(f"  * {line}")

    print("\n--- Lowest-Performing Student(s) ---")
    for line in _format_student_records(lowest_students_df):
        print(f"  * {line}")

    print("\n--- Subject-Wise Class Averages ---")
    for subject, avg in subject_averages.items():
        print(f"  * {subject:<10}: {avg:.2f}")
    print(f"  Best Subject(s)   : {best_subj_label} ({best_subject_avg:.2f})")
    print(f"  Weakest Subject(s): {weak_subj_label} ({weakest_subject_avg:.2f})")

    print("\n--- Academic Improvement Analysis ---")
    print(f"  Students with Average < 50 ({len(low_average_df)}):")
    for line in _format_student_records(low_average_df):
        print(f"    - {line}")
    print(f"  Students with Fail Status ({len(failed_students_df)}):")
    for line in _format_student_records(failed_students_df):
        print(f"    - {line}")
    print(f"  Students Needing Additional Support ({len(support_needed_df)}):")
    for line in _format_support_records(support_needed_df):
        print(f"    - {line}")

    print("\n--- Class Performance Breakdown ---")
    print(f"  Total Students  : {total_students}")
    print(f"  Class Average   : {class_average:.2f}")
    print(f"  Highest Average : {highest_avg:.2f}")
    print(f"  Lowest Average  : {lowest_avg:.2f}")
    print(f"  Passed Students : {passed_count} ({pass_percentage:.2f}%)")
    print(f"  Failed Students : {failed_count} ({fail_percentage:.2f}%)")

    print("\n--- Key Automated Insights ---")
    for idx, sentence in enumerate(text_insights, start=1):
        print(f"  {idx}. {sentence}")

    return {
        "total_students": total_students,
        "class_average": class_average,
        "highest_average": highest_avg,
        "lowest_average": lowest_avg,
        "top_students": top_students_df.copy(),
        "lowest_students": lowest_students_df.copy(),
        "subject_averages": subject_averages,
        "best_subjects": best_subjects,
        "best_subject_average": best_subject_avg,
        "weakest_subjects": weakest_subjects,
        "weakest_subject_average": weakest_subject_avg,
        "low_average_students": low_average_df.copy(),
        "failed_students": failed_students_df.copy(),
        "support_needed_students": support_needed_df.copy(),
        "passed_count": passed_count,
        "failed_count": failed_count,
        "pass_percentage": pass_percentage,
        "fail_percentage": fail_percentage,
        "grade_distribution": grade_counts,
        "text_insights": text_insights,
    }


def _annotate_bars(ax: plt.Axes, bars, labels: list[str], y_offset: float = 1.0) -> None:
    """Place value labels neatly centered above Matplotlib bar patches."""
    for bar, label in zip(bars, labels):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + y_offset,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="medium",
        )


def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    """Apply layout adjustments, save high-resolution PNG, and close the figure."""
    try:
        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def create_visualizations(
    performance_df: pd.DataFrame, output_dir: Path = OUTPUT_DIR
) -> list[Path]:
    """Generate and save all five academic performance PNG charts using Matplotlib."""
    if performance_df.empty:
        raise ValueError("Cannot create visualizations from an empty dataset.")

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_charts: list[Path] = []

    # Chart 1: Student-Wise Average Performance
    fig, ax = plt.subplots(figsize=(10, 6))
    names = performance_df["Name"].tolist()
    averages = performance_df["Average"].tolist()
    class_avg = float(np.mean(averages))

    bars = ax.bar(names, averages, color="#2E86AB", edgecolor="#1B4F72", width=0.6)
    ax.axhline(
        class_avg,
        color="#E67E22",
        linestyle="--",
        linewidth=1.5,
        label=f"Class Average ({class_avg:.2f})",
    )
    _annotate_bars(ax, bars, [f"{val:.2f}" for val in averages], y_offset=1.2)
    ax.set_title("Student-Wise Average Performance", fontsize=14, fontweight="bold", pad=28)
    ax.set_xlabel("Student Name", fontsize=11)
    ax.set_ylabel("Average Marks (out of 100)", fontsize=11)
    ax.set_ylim(0, 108)
    ax.tick_params(axis="x", rotation=30)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01))
    chart1_path = output_dir / "student_average.png"
    _save_figure(fig, chart1_path)
    saved_charts.append(chart1_path)

    # Chart 2: Subject-Wise Average Performance
    fig, ax = plt.subplots(figsize=(8, 6))
    subj_avgs = [float(np.mean(performance_df[subj])) for subj in SUBJECT_COLUMNS]
    best_avg = max(subj_avgs)
    weak_avg = min(subj_avgs)

    bar_colors = []
    for avg in subj_avgs:
        if np.isclose(avg, best_avg):
            bar_colors.append("#2CA02C")
        elif np.isclose(avg, weak_avg):
            bar_colors.append("#D62728")
        else:
            bar_colors.append("#4C72B0")

    bars = ax.bar(SUBJECT_COLUMNS, subj_avgs, color=bar_colors, edgecolor="#222222", width=0.55)
    labels = []
    for avg in subj_avgs:
        if np.isclose(avg, best_avg) and not np.isclose(best_avg, weak_avg):
            labels.append(f"{avg:.2f}\n(Highest)")
        elif np.isclose(avg, weak_avg) and not np.isclose(best_avg, weak_avg):
            labels.append(f"{avg:.2f}\n(Lowest)")
        else:
            labels.append(f"{avg:.2f}")
    _annotate_bars(ax, bars, labels, y_offset=1.2)
    ax.set_title("Subject-Wise Average Performance", fontsize=14, fontweight="bold", pad=32)
    ax.set_xlabel("Subject", fontsize=11)
    ax.set_ylabel("Class Average Marks (out of 100)", fontsize=11)
    ax.set_ylim(0, max(105, best_avg + 16))
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Add explicit legend patches so highest and lowest subjects are immediately clear
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#2CA02C", edgecolor="#222222", label="Highest Average"),
        Patch(facecolor="#D62728", edgecolor="#222222", label="Lowest Average"),
        Patch(facecolor="#4C72B0", edgecolor="#222222", label="Other Subjects"),
    ]
    ax.legend(
        handles=legend_handles,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
    )
    chart2_path = output_dir / "subject_average.png"
    _save_figure(fig, chart2_path)
    saved_charts.append(chart2_path)

    # Chart 3: Grade Distribution (handles zero-count grade categories cleanly)
    fig, ax = plt.subplots(figsize=(8, 6))
    grade_counts = performance_df["Grade"].value_counts().reindex(GRADE_ORDER, fill_value=0)
    total_students = int(grade_counts.sum())
    grade_colors = {
        "A+": "#1B9E77",
        "A": "#2E86AB",
        "B": "#66A61E",
        "C": "#E6AB02",
        "D": "#D95F02",
        "F": "#D62728",
    }

    nonzero_grades = [grade for grade in GRADE_ORDER if grade_counts[grade] > 0]
    nonzero_values = [int(grade_counts[grade]) for grade in nonzero_grades]
    nonzero_colors = [grade_colors[grade] for grade in nonzero_grades]

    ax.pie(
        nonzero_values,
        labels=nonzero_grades,
        colors=nonzero_colors,
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 10},
    )
    ax.axis("equal")
    ax.set_title("Student Grade Distribution", fontsize=14, fontweight="bold", pad=14)

    legend_entries = [
        Patch(
            facecolor=grade_colors[grade],
            edgecolor="white",
            label=(
                f"Grade {grade}: {int(grade_counts[grade])} "
                f"({(int(grade_counts[grade]) / total_students) * 100:.1f}%)"
            ),
        )
        for grade in GRADE_ORDER
    ]
    ax.legend(
        handles=legend_entries,
        title="Grades",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
    )
    chart3_path = output_dir / "grade_distribution.png"
    _save_figure(fig, chart3_path)
    saved_charts.append(chart3_path)

    # Chart 4: Subject Comparison (Grouped Bar Chart across all students)
    fig, ax = plt.subplots(figsize=(12, 6))
    x_positions = np.arange(len(names))
    bar_width = 0.2
    subject_colors = ["#1F77B4", "#2CA02C", "#FF7F0E", "#9467BD"]

    for idx, (subject, color) in enumerate(zip(SUBJECT_COLUMNS, subject_colors)):
        offset = (idx - 1.5) * bar_width
        ax.bar(
            x_positions + offset,
            performance_df[subject].tolist(),
            width=bar_width,
            label=subject,
            color=color,
            edgecolor="#333333",
            linewidth=0.5,
        )

    ax.set_title(
        "Student-Wise Subject Marks Comparison", fontsize=14, fontweight="bold", pad=34
    )
    ax.set_xlabel("Student Name", fontsize=11)
    ax.set_ylabel("Marks (out of 100)", fontsize=11)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=True)
    chart4_path = output_dir / "performance_comparison.png"
    _save_figure(fig, chart4_path)
    saved_charts.append(chart4_path)

    # Chart 5: Pass and Fail Analysis
    fig, ax = plt.subplots(figsize=(7, 5))
    passed_count = int((performance_df["Status"] == "Pass").sum())
    failed_count = int((performance_df["Status"] == "Fail").sum())
    statuses = ["Pass", "Fail"]
    counts = [passed_count, failed_count]
    percentages = [(count / total_students) * 100 for count in counts]

    bars = ax.bar(
        statuses,
        counts,
        color=["#2CA02C", "#D62728"],
        edgecolor="#222222",
        width=0.45,
    )
    status_labels = [f"{count} ({pct:.1f}%)" for count, pct in zip(counts, percentages)]
    _annotate_bars(ax, bars, status_labels, y_offset=0.25)
    ax.set_title("Pass and Fail Analysis", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Result Status", fontsize=11)
    ax.set_ylabel("Number of Students", fontsize=11)
    y_top = max(counts) + max(2, int(np.ceil(max(counts) * 0.25)))
    ax.set_ylim(0, y_top)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    chart5_path = output_dir / "pass_fail_analysis.png"
    _save_figure(fig, chart5_path)
    saved_charts.append(chart5_path)

    print_section("Step 6: Data Visualizations Generated")
    for path in saved_charts:
        print(f"  Saved: {path}")

    return saved_charts


def generate_final_report(
    performance_df: pd.DataFrame, insights: dict, output_dir: Path = OUTPUT_DIR
) -> Path:
    """Create and save a comprehensive performance report to outputs/performance_report.txt."""
    if performance_df.empty:
        raise ValueError("Cannot generate a final report for an empty dataset.")

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "performance_report.txt"

    # Format multi-line sections safely with empty-group guards
    top_lines = _format_student_records(insights["top_students"])
    low_lines = _format_student_records(insights["lowest_students"])
    support_lines = _format_support_records(insights["support_needed_students"])
    low_avg_lines = _format_student_records(insights["low_average_students"])
    failed_lines = _format_student_records(insights["failed_students"])

    best_subjects_str = ", ".join(insights["best_subjects"])
    weakest_subjects_str = ", ".join(insights["weakest_subjects"])

    subject_lines = [
        f"  - {subject:<10}: {avg:.2f}"
        for subject, avg in insights["subject_averages"].items()
    ]

    total_students = insights["total_students"]
    grade_lines = [
        (
            f"  - Grade {grade:<2}: {count} student(s) "
            f"({(count / total_students) * 100:.2f}%)"
        )
        for grade, count in insights["grade_distribution"].items()
    ]

    insight_lines = [
        f"  {idx}. {sentence}" for idx, sentence in enumerate(insights["text_insights"], start=1)
    ]

    conclusion_text = (
        f"Across the {total_students} evaluated students, the class achieved an overall "
        f"average score of {insights['class_average']:.2f} with a pass rate of "
        f"{insights['pass_percentage']:.2f}%. {best_subjects_str} emerged as the strongest "
        f"subject ({insights['best_subject_average']:.2f}), while {weakest_subjects_str} "
        f"recorded the lowest average ({insights['weakest_subject_average']:.2f}). "
    )
    if insights["support_needed_students"].empty:
        conclusion_text += (
            "Every student passed all subjects and maintained an average of at least 50."
        )
    else:
        support_count = len(insights["support_needed_students"])
        conclusion_text += (
            f"Targeted mentoring is recommended for the {support_count} student(s) "
            "identified as needing additional academic support, alongside extra practice "
            f"in {weakest_subjects_str}."
        )

    report_sections = [
        "=" * 70,
        "STUDENT ACADEMIC PERFORMANCE ANALYSIS - FINAL REPORT",
        "Codomax Digital Solutions - Data Science Internship | Task 1",
        "=" * 70,
        "",
        "1. PROJECT DESCRIPTION",
        "-" * 70,
        (
            "This Python-based Data Science project loads student academic marks from CSV, "
            "validates and cleans the records, calculates student totals, averages, "
            "percentages, grades, and pass/fail statuses, generates statistical insights, "
            "and exports visual charts and a structured performance report."
        ),
        "",
        "2. DATASET OVERVIEW",
        "-" * 70,
        f"  Source File         : {DATA_FILE.name}",
        f"  Total Students      : {total_students}",
        f"  Evaluated Subjects  : {', '.join(SUBJECT_COLUMNS)}",
        f"  Pass Criteria       : Minimum {PASS_MARK} marks in every subject",
        "",
        "3. SUBJECT-WISE AVERAGE MARKS",
        "-" * 70,
        *subject_lines,
        "",
        "4. STUDENT-WISE PERFORMANCE SUMMARY",
        "-" * 70,
        performance_df.to_string(index=False),
        "",
        "5. TOP-PERFORMING & LOWEST-PERFORMING STUDENTS",
        "-" * 70,
        "  Top-Performing Student(s):",
        *[f"    * {line}" for line in top_lines],
        "  Lowest-Performing Student(s):",
        *[f"    * {line}" for line in low_lines],
        "",
        "6. GRADE DISTRIBUTION",
        "-" * 70,
        *grade_lines,
        "",
        "7. PASS & FAIL STATISTICS",
        "-" * 70,
        f"  Class Average   : {insights['class_average']:.2f}",
        f"  Highest Average : {insights['highest_average']:.2f}",
        f"  Lowest Average  : {insights['lowest_average']:.2f}",
        f"  Passed Students : {insights['passed_count']}",
        f"  Failed Students : {insights['failed_count']}",
        f"  Pass Percentage : {insights['pass_percentage']:.2f}%",
        f"  Fail Percentage : {insights['fail_percentage']:.2f}%",
        "",
        "8. SUBJECT BENCHMARKS",
        "-" * 70,
        f"  Best-Performing Subject(s)   : {best_subjects_str} ({insights['best_subject_average']:.2f})",
        f"  Weakest-Performing Subject(s): {weakest_subjects_str} ({insights['weakest_subject_average']:.2f})",
        "",
        "9. STUDENTS NEEDING IMPROVEMENT",
        "-" * 70,
        f"  Students with Average < 50 ({len(insights['low_average_students'])}):",
        *[f"    - {line}" for line in low_avg_lines],
        f"  Students with Fail Status ({len(insights['failed_students'])}):",
        *[f"    - {line}" for line in failed_lines],
        f"  Combined Students Needing Additional Support ({len(insights['support_needed_students'])}):",
        *[f"    - {line}" for line in support_lines],
        "",
        "10. OVERALL CLASS PERFORMANCE INSIGHTS",
        "-" * 70,
        *insight_lines,
        "",
        "11. FINAL CONCLUSION",
        "-" * 70,
        conclusion_text,
        "",
        "=" * 70,
    ]

    report_path.write_text("\n".join(report_sections) + "\n", encoding="utf-8")

    print_section("Step 7: Final Academic Report Generated")
    print(f"  Saved: {report_path}")
    return report_path


def main() -> int:
    """Execute the complete Student Academic Performance Analysis pipeline."""
    # Step 1: Display project title
    print("=" * 50)
    print("Student Academic Performance Analysis")
    print("Codomax Digital Solutions - Data Science Internship")
    print("=" * 50)

    try:
        # Step 2: Load dataset and show initial overview
        df = load_student_data(DATA_FILE)
        display_dataset_overview(df)

        # Step 3: Clean and validate dataset
        cleaned_df = clean_student_data(df)

        # Step 4: Calculate performance metrics and display performance table
        performance_df = calculate_student_performance(cleaned_df)
        display_performance_report(performance_df)

        # Step 5: Generate advanced insights
        insights = generate_performance_insights(performance_df)

        # Step 6: Generate and save all five visualizations
        chart_paths = create_visualizations(performance_df, output_dir=OUTPUT_DIR)

        # Step 7: Generate and save final performance report
        report_path = generate_final_report(performance_df, insights, output_dir=OUTPUT_DIR)

        # Step 8: Verify all output files exist and are non-empty before final success
        expected_outputs = [*chart_paths, report_path]
        missing_or_empty = [
            path for path in expected_outputs if not path.exists() or path.stat().st_size == 0
        ]
        if missing_or_empty:
            raise OSError(
                f"Expected output files were not created properly: {missing_or_empty}"
            )

        print_section("Pipeline Execution Complete")
        print(f"Processed {len(performance_df)} student records successfully.")
        print(f"Charts saved ({len(chart_paths)}): {OUTPUT_DIR}")
        print(f"Final report saved  : {report_path}")
        print("Status: All analysis stages, charts, and report completed successfully.")
        return 0
    except FileNotFoundError as error:
        print(f"\nError: {error}")
        print("Please verify required files exist and try again.")
        sys.exit(1)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as error:
        print(f"\nData Error: {error}")
        sys.exit(1)
    except OSError as error:
        print(f"\nFile Access / Output Error: {error}")
        sys.exit(1)
    except Exception as error:
        print(f"\nUnexpected Error: {error}")
        sys.exit(1)


if __name__ == "__main__":
    sys.exit(main())
