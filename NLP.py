import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")


dataset = pd.read_csv(r"C:\Users\banga\Downloads\netflix_titles.csv")
dataset.head()

dict = {}
for i in list(dataset.columns):
    dict[i] = dataset[i].value_counts().shape[0]    
print(pd.DataFrame(dict,index = ["Unique counts"]).transpose())

temp = dataset.isnull().sum()
uniq = pd.DataFrame({'Columns': temp.index, 'Missing values': temp.values})
uniq

from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(stop_words='english')
dataset['description'] = dataset['description'].fillna('')
tfidf_matrix = tfidf.fit_transform(dataset['description'])
tfidf_matrix.shape


from sklearn.metrics.pairwise import linear_kernel
cosine_sim = linear_kernel(tfidf_matrix,tfidf_matrix)

indices = pd.Series(dataset.index, index = dataset['title']).drop_duplicates()


def get_recommendations(title, cosine_sim=cosine_sim):
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]
    movie_indices = [i[0] for i in sim_scores]
    return dataset['title'].iloc[movie_indices]


get_recommendations('3 Idiots')#get_recommendations('Black Panther')