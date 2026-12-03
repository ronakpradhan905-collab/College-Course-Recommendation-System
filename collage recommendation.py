import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Create course catalogue
courses = {
    "Course": [
        "Python Programming",
        "Data Science",
        "Machine Learning",
        "Web Development",
        "Artificial Intelligence",
        "Database Management",
        "Data Analysis",
        "Cyber Security",
        "Cloud Computing",
        "Software Engineering"
    ],

    "Description": [
        "Learn Python programming, variables, loops, functions and coding.",
        "Learn data science, statistics, Python, data visualization and analysis.",
        "Learn machine learning algorithms, predictive models and artificial intelligence.",
        "Learn HTML, CSS, JavaScript and frontend web development.",
        "Learn artificial intelligence, neural networks, deep learning and intelligent systems.",
        "Learn SQL, database design, data storage and database management.",
        "Learn data analysis, Excel, Python, statistics and data visualization.",
        "Learn network security, ethical hacking and information protection.",
        "Learn cloud platforms, AWS, Azure and cloud infrastructure.",
        "Learn software development, programming, testing and project management."
    ]
}

df = pd.DataFrame(courses)

# Step 2: Convert course descriptions into TF-IDF vectors
vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(df["Description"])

# Step 3: Function to recommend courses
def recommend_courses():

    print("\n===== College Course Recommendation System =====")

    interest = input("\nEnter your interests or learning goal: ")

    # Convert user query into TF-IDF vector
    query_vector = vectorizer.transform([interest])

    # Calculate cosine similarity
    similarity_scores = cosine_similarity(
        query_vector, tfidf_matrix
    ).flatten()

    # Add similarity scores to dataframe
    result = df.copy()
    result["Similarity Score"] = similarity_scores

    # Sort courses by similarity score
    result = result.sort_values(
        by="Similarity Score",
        ascending=False
    )

    # Display top 3 recommendations
    print("\n===== Top 3 Recommended Courses =====")

    for index, row in result.head(3).iterrows():
        print("\nCourse:", row["Course"])
        print("Description:", row["Description"])
        print("Similarity Score:",
              round(row["Similarity Score"] * 100, 2), "%")

# Step 4: Allow repeated searches
while True:

    recommend_courses()

    choice = input("\nDo you want to search again? (yes/no): ")

    if choice.lower() != "yes":
        print("\nThank you for using the Course Recommendation System!")
        break
