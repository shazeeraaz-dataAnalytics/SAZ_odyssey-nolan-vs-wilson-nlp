import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load extracted datasets
w_df = pd.read_csv('wilson_tagged_dialogues.csv')
n_df = pd.read_csv('nolan_tagged_dialogues.csv')

characters = ['Odysseus', 'Penelope', 'Telemachus', 'Eumaeus', 'Antinous']
records = []

for char in characters:
    # Extract dialogues per character
    w_lines = w_df[w_df['Speaker'].astype(str).str.contains(char, case=False, na=False)]['Dialogue'].dropna().tolist()
    n_lines = n_df[n_df['Speaker'].astype(str).str.contains(char, case=False, na=False)]['Dialogue'].dropna().tolist()
    
    w_text = " ".join([str(l) for l in w_lines])
    n_text = " ".join([str(l) for l in n_lines])
    
    wc_wilson = len(w_text.split())
    wc_nolan = len(n_text.split())
    
    sim_score = 0.0
    if wc_wilson > 0 and wc_nolan > 0:
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform([w_text, n_text])
        sim_score = round(float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]) * 100, 2)
        
    compression = round(wc_nolan / wc_wilson, 2) if wc_wilson > 0 else 0.0

    records.append({
        'Character': char,
        'Wilson_Word_Count': wc_wilson,
        'Nolan_Word_Count': wc_nolan,
        'Compression_Ratio': compression,
        'Lexical_Similarity_Pct': sim_score
    })

out_df = pd.DataFrame(records)
out_df.to_csv('tableau_odyssey_analysis.csv', index=False)
print("Successfully generated tableau_odyssey_analysis.csv!")
