import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from google import genai


st.set_page_config(page_title="Auto EDA Assistant", layout="wide")
st.write("App started")


GEMINI_MODEL = "gemini-2.0-flash"


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def coerce_numeric_like_columns(df):
    cleaned_df = df.copy()
    for col in cleaned_df.columns:
        series = cleaned_df[col]
        if pd.api.types.is_numeric_dtype(series):
            continue

        coerced = pd.to_numeric(series, errors="coerce")
        non_null_count = int(series.notna().sum())
        coerced_count = int(coerced.notna().sum())

        if non_null_count > 0 and coerced_count / non_null_count >= 0.8:
            cleaned_df[col] = coerced

    return cleaned_df


def get_numeric_columns(df):
    return df.select_dtypes(include=["number"]).columns


def reset_chat_for_new_file(uploaded_file):
    current_file_id = f"{uploaded_file.name}-{uploaded_file.size}"
    previous_file_id = st.session_state.get("active_file_id")
    if previous_file_id != current_file_id:
        st.session_state.chat_history = []
        st.session_state.active_file_id = current_file_id


def normalize_text(text):
    return "".join(ch.lower() for ch in str(text) if ch.isalnum())


def find_column_from_question(question, df):
    question_lower = question.lower()
    normalized_question = normalize_text(question)

    for col in df.columns:
        col_str = str(col)
        if col_str.lower() in question_lower:
            return col

    normalized_map = {col: normalize_text(col) for col in df.columns}
    matching_cols = [col for col, norm_col in normalized_map.items() if norm_col and norm_col in normalized_question]
    if matching_cols:
        matching_cols.sort(key=lambda col: len(normalized_map[col]), reverse=True)
        return matching_cols[0]

    return None


def format_column_summary(df, column):
    series = df[column]
    lines = [
        f"### Summary of `{column}`",
        f"- Data type: {series.dtype}",
        f"- Non-null values: {int(series.count())}",
        f"- Missing values: {int(series.isnull().sum())}",
        f"- Unique values: {int(series.nunique(dropna=True))}",
    ]

    if pd.api.types.is_numeric_dtype(series):
        clean_series = pd.to_numeric(series, errors="coerce").dropna()
        if not clean_series.empty:
            lines.extend(
                [
                    f"- Mean: {clean_series.mean():.2f}",
                    f"- Median: {clean_series.median():.2f}",
                    f"- Min: {clean_series.min():.2f}",
                    f"- Max: {clean_series.max():.2f}",
                    f"- Std Dev: {clean_series.std():.2f}",
                ]
            )
    else:
        top_values = series.dropna().astype(str).value_counts().head(3)
        if not top_values.empty:
            lines.append("- Top values: " + ", ".join([f"{idx} ({val})" for idx, val in top_values.items()]))

    return "\n".join(lines)


def suggest_target_column(df):
    candidate_keywords = ["target", "label", "class", "survived", "species", "outcome", "y", "result"]
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword == col_lower or keyword in col_lower for keyword in candidate_keywords):
            return col

    low_cardinality = []
    for col in df.columns:
        unique_count = df[col].nunique(dropna=True)
        if 2 <= unique_count <= 10:
            low_cardinality.append((col, unique_count))

    if low_cardinality:
        low_cardinality.sort(key=lambda item: item[1])
        return low_cardinality[0][0]

    return None


def answer_value_count_question(question, df, column):
    if column is None:
        return None

    question_lower = question.lower()
    series = df[column].astype(str).str.lower()
    tokens = [token.strip(" ?,.!:'\"") for token in question_lower.split()]
    stop_words = {
        "how", "many", "rows", "are", "is", "in", "the", "column", "with", "value",
        "equal", "equals", "to", "of", "for", "count", "dataset", "where", "have",
    }

    value_tokens = [token for token in tokens if token and token not in stop_words and token != str(column).lower()]
    if not value_tokens:
        return None

    candidate_phrase = " ".join(value_tokens)
    exact_matches = int((series == candidate_phrase).sum())
    if exact_matches > 0:
        return f"There are {exact_matches} rows where `{column}` is `{candidate_phrase}`."

    partial_matches = int(series.str.contains(candidate_phrase, na=False, regex=False).sum())
    if partial_matches > 0:
        return f"There are {partial_matches} rows where `{column}` contains `{candidate_phrase}`."

    return None


def build_dataset_context(df, total_missing, outlier_summary, corr):
    numeric_df = df.select_dtypes(include=["number"])
    missing_by_col = df.isnull().sum().sort_values(ascending=False)
    top_missing = missing_by_col[missing_by_col > 0].head(5)

    top_outliers = (
        pd.Series(outlier_summary).sort_values(ascending=False).head(5)
        if outlier_summary
        else pd.Series(dtype="int64")
    )

    corr_lines = []
    if not corr.empty and corr.shape[0] > 1:
        corr_pairs = []
        for i, left_col in enumerate(corr.columns):
            for right_col in corr.columns[i + 1 :]:
                corr_value = corr.loc[left_col, right_col]
                corr_pairs.append((left_col, right_col, corr_value))
        corr_pairs.sort(key=lambda item: abs(item[2]), reverse=True)
        for left_col, right_col, corr_value in corr_pairs[:5]:
            corr_lines.append(f"{left_col} vs {right_col}: {corr_value:.3f}")

    numeric_summary_text = "No numeric columns available."
    if not numeric_df.empty:
        numeric_summary_text = numeric_df.describe().round(2).to_string()

    context_parts = [
        f"Rows: {df.shape[0]}",
        f"Columns: {df.shape[1]}",
        f"Column names: {', '.join(map(str, df.columns.tolist()))}",
        f"Data types:\n{df.dtypes.to_string()}",
        f"Total missing values: {total_missing}",
        "Top missing columns:",
        top_missing.to_string() if not top_missing.empty else "No missing values.",
        "Outlier counts by top columns:",
        top_outliers.to_string() if not top_outliers.empty else "No outliers detected.",
        "Top correlations:",
        "\n".join(corr_lines) if corr_lines else "No correlation pairs available.",
        "Numeric summary:",
        numeric_summary_text,
        "Sample rows:",
        df.head(5).to_string(index=False),
    ]
    return "\n\n".join(context_parts)


def generate_local_insights(df, total_missing, outlier_summary, corr):
    numeric_df = df.select_dtypes(include=["number"])
    num_rows, num_cols = df.shape
    total_outliers = int(sum(outlier_summary.values())) if outlier_summary else 0
    strong_corr = False
    if not corr.empty:
        strong_corr = (corr.abs() > 0.7).sum().sum() > len(corr)

    insights = []
    insights.append("### Local EDA Insights")
    insights.append(f"- Dataset size: {num_rows} rows and {num_cols} columns.")

    if total_missing == 0:
        insights.append("- Data quality: no missing values were detected.")
    else:
        top_missing = df.isnull().sum().sort_values(ascending=False)
        top_missing = top_missing[top_missing > 0].head(3)
        if top_missing.empty:
            insights.append(
                f"- Data quality: {total_missing} missing values were detected. Missing-value handling is recommended."
            )
        else:
            top_missing_text = ", ".join([f"{col} ({count})" for col, count in top_missing.items()])
            insights.append(
                f"- Data quality: {total_missing} missing values were detected, mainly in {top_missing_text}."
            )

    if total_outliers == 0:
        insights.append("- Outliers: no major outliers were detected with the IQR method.")
    else:
        top_outlier_cols = pd.Series(outlier_summary).sort_values(ascending=False).head(3)
        top_outlier_text = ", ".join([f"{col} ({count})" for col, count in top_outlier_cols.items() if count > 0])
        if top_outlier_text:
            insights.append(f"- Outliers: potential outliers are concentrated in {top_outlier_text}.")
        else:
            insights.append(
                f"- Outliers: {total_outliers} potential outliers were detected. Review extreme values before modeling."
            )

    if strong_corr:
        insights.append("- Correlation: strong correlation exists among numeric features, so multicollinearity checks may help.")
    else:
        insights.append("- Correlation: no strong correlation pattern was detected among numeric features.")

    if numeric_df.empty:
        insights.append("- Preprocessing: encode categorical columns and inspect text or date fields before modeling.")
        insights.append("- Suggested models: tree-based classifiers or regressors can be a good starting point after encoding.")
    else:
        skewed_cols = []
        for col in numeric_df.columns:
            series = numeric_df[col].dropna()
            if not series.empty and abs(series.skew()) > 1:
                skewed_cols.append(col)

        if skewed_cols:
            insights.append(
                f"- Preprocessing: consider robust scaling or log transforms for skewed columns like {', '.join(skewed_cols[:5])}."
            )
        else:
            insights.append("- Preprocessing: standard scaling or normalization may be enough for most numeric columns.")

        insights.append("- Suggested models: Logistic Regression, Random Forest, XGBoost, or clustering methods if labels are not available.")

    insights.append("")
    insights.append("_Fallback mode was used because Gemini was unavailable or quota-limited._")
    return "\n".join(insights)


def call_gemini(prompt_text):
    client = get_gemini_client()
    if client is None:
        return {
            "mode": "fallback",
            "message": "GEMINI_API_KEY is not set. Using local analysis instead.",
            "content": None,
        }

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt_text,
        )
        return {
            "mode": "gemini",
            "message": None,
            "content": response.text,
        }
    except Exception as e:
        error_text = str(e)
        if "RESOURCE_EXHAUSTED" in error_text or "429" in error_text:
            message = "Gemini quota exceeded for this project. Using local analysis instead."
        elif "NOT_FOUND" in error_text or "404" in error_text:
            message = f"The configured Gemini model `{GEMINI_MODEL}` is unavailable. Using local analysis instead."
        else:
            message = f"Gemini request failed: {error_text}"
        return {
            "mode": "fallback",
            "message": message,
            "content": None,
        }


def generate_ai_insights(summary_text, fallback_text):
    prompt_text = f"""
You are a professional data analyst.

Analyze the dataset and provide:
1. Key insights
2. Data quality issues
3. Preprocessing steps
4. Suggested ML models

Dataset Summary:
{summary_text}
"""
    result = call_gemini(prompt_text)
    if result["mode"] == "gemini":
        return result
    result["content"] = fallback_text
    return result


def answer_question_locally(question, df, total_missing, outlier_summary, corr):
    question_lower = question.lower()
    numeric_df = df.select_dtypes(include=["number"])
    missing_by_col = df.isnull().sum().sort_values(ascending=False)
    matched_col = find_column_from_question(question, df)

    if "row" in question_lower and "how many" in question_lower:
        return f"The dataset has {df.shape[0]} rows."

    if ("column" in question_lower or "feature" in question_lower) and "how many" in question_lower:
        return f"The dataset has {df.shape[1]} columns: {', '.join(map(str, df.columns.tolist()))}."

    if "missing" in question_lower or "null" in question_lower or "na" in question_lower:
        top_missing = missing_by_col[missing_by_col > 0].head(5)
        if top_missing.empty:
            return "There are no missing values in this dataset."
        top_missing_text = ", ".join([f"{col} ({count})" for col, count in top_missing.items()])
        return f"There are {total_missing} missing values in total. The columns with the most missing values are {top_missing_text}."

    if "outlier" in question_lower:
        top_outliers = pd.Series(outlier_summary).sort_values(ascending=False).head(5)
        top_outliers = top_outliers[top_outliers > 0]
        if top_outliers.empty:
            return "No major outliers were detected using the IQR method."
        top_outlier_text = ", ".join([f"{col} ({count})" for col, count in top_outliers.items()])
        return f"Potential outliers were found mainly in {top_outlier_text}."

    if "correlation" in question_lower or "correlated" in question_lower:
        if corr.empty or corr.shape[0] < 2:
            return "There are not enough numeric columns to compute useful correlations."
        corr_pairs = []
        for i, left_col in enumerate(corr.columns):
            for right_col in corr.columns[i + 1 :]:
                corr_pairs.append((left_col, right_col, corr.loc[left_col, right_col]))
        corr_pairs.sort(key=lambda item: abs(item[2]), reverse=True)
        if matched_col is not None and matched_col in corr.columns:
            related_pairs = [item for item in corr_pairs if item[0] == matched_col or item[1] == matched_col]
            if related_pairs:
                left_col, right_col, corr_value = related_pairs[0]
                other_col = right_col if left_col == matched_col else left_col
                return f"The strongest correlation involving `{matched_col}` is with `{other_col}` at {corr_value:.3f}."
        left_col, right_col, corr_value = corr_pairs[0]
        return f"The strongest correlation is between `{left_col}` and `{right_col}` with a value of {corr_value:.3f}."

    if "mean" in question_lower or "average" in question_lower:
        if matched_col is not None and matched_col in numeric_df.columns:
            return f"The mean of `{matched_col}` is {numeric_df[matched_col].mean():.2f}."
        if not numeric_df.empty:
            return "Please mention a numeric column name to get its mean. Available numeric columns are: " + ", ".join(map(str, numeric_df.columns.tolist()))

    if "median" in question_lower:
        if matched_col is not None and matched_col in numeric_df.columns:
            return f"The median of `{matched_col}` is {numeric_df[matched_col].median():.2f}."
        if not numeric_df.empty:
            return "Please mention a numeric column name to get its median. Available numeric columns are: " + ", ".join(map(str, numeric_df.columns.tolist()))

    if "min" in question_lower or "minimum" in question_lower:
        if matched_col is not None and matched_col in numeric_df.columns:
            return f"The minimum of `{matched_col}` is {numeric_df[matched_col].min():.2f}."

    if "max" in question_lower or "maximum" in question_lower:
        if matched_col is not None and matched_col in numeric_df.columns:
            return f"The maximum of `{matched_col}` is {numeric_df[matched_col].max():.2f}."

    if "std" in question_lower or "standard deviation" in question_lower:
        if matched_col is not None and matched_col in numeric_df.columns:
            return f"The standard deviation of `{matched_col}` is {numeric_df[matched_col].std():.2f}."

    if "unique" in question_lower:
        if matched_col is not None:
            return f"The column `{matched_col}` has {df[matched_col].nunique(dropna=True)} unique values."

    if "summary" in question_lower or "describe" in question_lower or "about" in question_lower:
        if matched_col is not None:
            return format_column_summary(df, matched_col)

    if "target" in question_lower:
        target_col = suggest_target_column(df)
        if target_col is None:
            return "I could not confidently infer a target column. If you tell me the prediction column name, I can suggest models more precisely."
        return f"A likely target column is `{target_col}` based on its name or low-cardinality pattern."

    if "suggest" in question_lower or "model" in question_lower:
        target_col = suggest_target_column(df)
        if numeric_df.empty:
            return "Start with categorical encoding and then try tree-based models. If you have a target column, I can suggest models more precisely."
        if target_col is not None:
            target_unique = df[target_col].nunique(dropna=True)
            if target_unique <= 10:
                return f"`{target_col}` looks like a possible target column. Good starting models are Logistic Regression, Random Forest Classifier, and XGBoost Classifier."
            return f"`{target_col}` may be a target column. Good starting models are Linear Regression, Random Forest Regressor, and XGBoost Regressor."
        return "A good starting point is Logistic Regression or Random Forest for classification, and Linear Regression or Random Forest Regressor for regression."

    if "column" in question_lower and ("name" in question_lower or "list" in question_lower):
        return "The dataset columns are: " + ", ".join(map(str, df.columns.tolist()))

    if any(phrase in question_lower for phrase in ["how many", "count", "number of"]):
        value_count_answer = answer_value_count_question(question, df, matched_col)
        if value_count_answer is not None:
            return value_count_answer

    return (
        "I can answer questions about rows, columns, missing values, outliers, correlations, column summaries, value counts, means, medians, and model suggestions. "
        "Try a question like 'Give me a summary of Age', 'How many rows have Sex male?', or 'Which column could be the target?'."
    )


def answer_dataset_question(question, dataset_context, df, total_missing, outlier_summary, corr):
    prompt_text = f"""
You are a helpful dataset assistant inside a Streamlit EDA app.
Answer the user's question using only the provided dataset context.
If the answer is uncertain, say so clearly.
Keep the answer concise and practical.

Dataset context:
{dataset_context}

User question:
{question}
"""
    result = call_gemini(prompt_text)
    if result["mode"] == "gemini":
        return result

    result["content"] = answer_question_locally(question, df, total_missing, outlier_summary, corr)
    return result


st.title("Auto EDA Assistant")
st.write("Upload a CSV or Excel file to begin Exploratory Data Analysis")

uploaded_file = st.file_uploader("Upload your dataset", type=["csv", "xlsx"])

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if uploaded_file is not None:
    try:
        reset_chat_for_new_file(uploaded_file)

        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.write("File Name:", uploaded_file.name)
        st.success("Dataset Loaded Successfully!")

        df = df.replace({",": ""}, regex=True)
        df = coerce_numeric_like_columns(df)

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Cleaned Data", csv, "cleaned_data.csv", "text/csv")

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        st.subheader("Dataset Shape")
        st.write("Rows:", df.shape[0])
        st.write("Columns:", df.shape[1])

        st.subheader("Column Names")
        st.write(list(df.columns))

        st.subheader("Column Data Types")
        dtype_df = df.dtypes.reset_index()
        dtype_df.columns = ["Column Name", "Data Type"]
        st.dataframe(dtype_df)

        st.subheader("Missing Values")
        missing_values = df.isnull().sum().reset_index()
        missing_values.columns = ["Column Name", "Missing Values"]
        st.dataframe(missing_values)

        total_missing = int(df.isnull().sum().sum())

        if total_missing == 0:
            st.success("Dataset is clean (no missing values)")
        else:
            st.warning("Dataset contains missing values")

        st.subheader("Column Analysis")
        selected_col = st.selectbox("Select a column", df.columns)
        st.write(df[selected_col].describe(include="all"))

        st.subheader("Basic Statistics")

        mean_df = df.mean(numeric_only=True).reset_index()
        mean_df.columns = ["Column Name", "Mean"]
        st.write("Mean")
        st.dataframe(mean_df)

        median_df = df.median(numeric_only=True).reset_index()
        median_df.columns = ["Column Name", "Median"]
        st.write("Median")
        st.dataframe(median_df)

        st.write("Mode")
        if not df.mode().empty:
            mode_df = df.mode().iloc[0].reset_index()
            mode_df.columns = ["Column Name", "Mode"]
        else:
            mode_df = pd.DataFrame(columns=["Column Name", "Mode"])
        st.dataframe(mode_df)

        st.subheader("Advanced Statistics")

        count_df = df.count().reset_index()
        count_df.columns = ["Column Name", "Count"]
        st.write("Count of Non-Missing Values")
        st.dataframe(count_df)

        unique_df = df.nunique().reset_index()
        unique_df.columns = ["Column Name", "Unique Values"]
        st.write("Unique Values Per Column")
        st.dataframe(unique_df)

        min_df = df.min(numeric_only=True).reset_index()
        min_df.columns = ["Column Name", "Minimum"]
        st.write("Minimum Values")
        st.dataframe(min_df)

        max_df = df.max(numeric_only=True).reset_index()
        max_df.columns = ["Column Name", "Maximum"]
        st.write("Maximum Values")
        st.dataframe(max_df)

        std_df = df.std(numeric_only=True).reset_index()
        std_df.columns = ["Column Name", "Standard Deviation"]
        st.write("Standard Deviation")
        st.dataframe(std_df)

        var_df = df.var(numeric_only=True).reset_index()
        var_df.columns = ["Column Name", "Variance"]
        st.write("Variance")
        st.dataframe(var_df)

        st.subheader("Histogram")
        numeric_cols = get_numeric_columns(df)

        if len(numeric_cols) > 0:
            hist_col = st.selectbox("Choose column for histogram", numeric_cols)
            plt.figure()
            sns.histplot(df[hist_col].dropna(), kde=True)
            st.pyplot(plt)

        st.subheader("Boxplot")

        if len(numeric_cols) > 0:
            box_col = st.selectbox("Choose column for boxplot", numeric_cols, key="box")
            plt.figure()
            sns.boxplot(x=df[box_col].dropna())
            st.pyplot(plt)

        st.subheader("Outlier Detection (IQR Method)")
        outlier_summary = {}

        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            outliers = df[(df[col] < lower) | (df[col] > upper)]
            outlier_summary[col] = int(outliers.shape[0])

        outlier_df = pd.DataFrame.from_dict(outlier_summary, orient="index", columns=["Outlier Count"])
        st.dataframe(outlier_df)

        st.subheader("Correlation Matrix")
        corr = df.corr(numeric_only=True)
        st.dataframe(corr)

        if not corr.empty:
            corr_no_diag = corr.where(~np.eye(corr.shape[0], dtype=bool))
            max_corr = corr_no_diag.abs().max().max()
            st.write("Strongest Correlation Value:", max_corr)

        st.subheader("Correlation Heatmap")
        if corr.empty:
            st.warning("No numeric columns available for correlation")
        else:
            plt.clf()
            plt.figure(figsize=(10, 6))
            sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
            st.pyplot(plt)

        st.subheader("EDA Summary for AI")

        num_rows = df.shape[0]
        num_cols = df.shape[1]
        total_outliers = int(sum(outlier_summary.values())) if outlier_summary else 0
        strong_corr = False
        if not corr.empty:
            strong_corr = (corr.abs() > 0.7).sum().sum() > len(corr)

        eda_summary = f"""
        Dataset contains {num_rows} rows and {num_cols} columns.

        Missing Values:
        There are {total_missing} missing values in the dataset.

        Outliers:
        Total outliers detected across numeric columns: {total_outliers}.

        Correlation:
        Strong correlations present: {'Yes' if strong_corr else 'No'}.

        Conclusion:
        The dataset is {'clean' if total_missing == 0 else 'requires preprocessing'}
        and is suitable for further analysis.
        """

        dataset_context = build_dataset_context(df, total_missing, outlier_summary, corr)
        st.text_area("Generated EDA Summary (for AI use)", eda_summary, height=220)

        st.subheader("AI Generated Insights")
        fallback_output = generate_local_insights(df, total_missing, outlier_summary, corr)

        if st.button("Generate AI Insights"):
            with st.spinner("Analyzing your dataset..."):
                ai_result = generate_ai_insights(eda_summary, fallback_output)
                if ai_result["message"]:
                    st.warning(ai_result["message"])
                st.markdown(ai_result["content"])

        st.subheader("Ask Questions About Your Dataset")
        st.caption("Examples: Which columns have the most missing values? What is the mean Fare? Which features are highly correlated?")

        if st.session_state.chat_history:
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

        user_question = st.chat_input("Ask a question about this dataset")

        if user_question:
            st.session_state.chat_history.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                with st.spinner("Answering your question..."):
                    chat_result = answer_dataset_question(
                        user_question,
                        dataset_context,
                        df,
                        total_missing,
                        outlier_summary,
                        corr,
                    )
                    if chat_result["message"]:
                        st.warning(chat_result["message"])
                    st.markdown(chat_result["content"])

            st.session_state.chat_history.append(
                {"role": "assistant", "content": chat_result["content"]}
            )

        st.subheader("Combined Summary Table")

        numeric_df = df.select_dtypes(include=["number"])
        if numeric_df.empty:
            st.warning("No numeric columns available for summary statistics.")
        else:
            modes = numeric_df.mode()
            mode_series = (
                modes.iloc[0]
                if not modes.empty
                else pd.Series([None] * len(numeric_df.columns), index=numeric_df.columns)
            )

            summary_table = pd.DataFrame(
                {
                    "Count": numeric_df.count(),
                    "Unique": numeric_df.nunique(),
                    "Min": numeric_df.min(),
                    "Max": numeric_df.max(),
                    "Mean": numeric_df.mean(),
                    "Median": numeric_df.median(),
                    "Mode": mode_series,
                    "Std Dev": numeric_df.std(),
                    "Variance": numeric_df.var(),
                }
            )
            summary_table.index.name = "Column Name"
            st.dataframe(summary_table)

    except Exception as e:
        st.error(f"Error loading file: {e}")
        st.exception(e)
