import streamlit as st
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import folium
from streamlit_folium import st_folium

df = pd.read_csv('Dataset.csv')
st.write(df.head())

df.fillna('', inplace=True)

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoded_features = encoder.fit_transform(df[['Cuisines', 'Price range']])
df_features = np.hstack([encoded_features, df[['Aggregate rating']].values])
feature_columns = encoder.get_feature_names_out(['Cuisines', 'Price range'])
df_features = pd.DataFrame(df_features, columns=np.append(feature_columns, 'Aggregate rating'))

st.sidebar.header('Enter Your Preferences')
user_cuisine = st.sidebar.text_input("Preferred Cuisine (type new or select below)", value="")
selected_cuisine = st.sidebar.selectbox("Select Cuisine (optional)", [""] + list(df['Cuisines'].unique()))
if selected_cuisine:
    user_cuisine = selected_cuisine

user_price_range = st.sidebar.selectbox("Preferred Price Range", df['Price range'].unique())
user_rating = st.sidebar.slider("Preferred Rating", min_value=0.0, max_value=5.0, step=0.1)
st.sidebar.write("You selected:", user_cuisine, user_price_range, user_rating)

if user_cuisine not in df['Cuisines'].unique():
    df = df.append({'Cuisines': user_cuisine}, ignore_index=True)

encoded_features = encoder.fit_transform(df[['Cuisines', 'Price range']])
user_pref_encoded = encoder.transform([[user_cuisine, user_price_range]])
user_pref_vector = np.hstack([user_pref_encoded, [[user_rating]]])

df_features = np.hstack([encoded_features, df[['Aggregate rating']].values])
df_features = pd.DataFrame(df_features, columns=np.append(feature_columns, 'Aggregate rating'))

similarity_scores = cosine_similarity(user_pref_vector, df_features.values)
top_indices = similarity_scores[0].argsort()[::-1][:5]

st.header("Recommended Restaurants")
recommended_restaurants = df.iloc[top_indices]
for index, row in recommended_restaurants.iterrows():
    st.subheader(f"{row['Restaurant Name']}")
    st.write(f"Cuisine: {row['Cuisines']}")
    st.write(f"Price Range: {row['Price range']}")
    st.write(f"Rating: {row['Aggregate rating']}")

m = folium.Map(location=[recommended_restaurants.iloc[0]['Latitude'], recommended_restaurants.iloc[0]['Longitude']], zoom_start=13)
for idx, row in recommended_restaurants.iterrows():
    folium.Marker(
        location=[row['Latitude'], row['Longitude']],
        popup=f"Restaurant: {row['Restaurant Name']}\nRating: {row['Aggregate rating']}"
    ).add_to(m)

st_folium(m, width=700, height=500)
