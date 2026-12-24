import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import pipeline

#load CSV file
file_path = 'amazon_stocks_news_filtered.csv'
df = pd.read_csv(file_path)

# load FinBERT  tokenizer
tokenizer = BertTokenizer.from_pretrained('yiyanghkust/finbert-tone')
model = BertForSequenceClassification.from_pretrained('yiyanghkust/finbert-tone')

# create Hugging Face pipeline
nlp = pipeline('sentiment-analysis', model=model, tokenizer=tokenizer)

# define a function 
def analyze_sentiment(text):
    result = nlp(text[:512])  
    return result[0]['label'], result[0]['score']

df['sentiment'], df['confidence'] = zip(*df['details'].apply(analyze_sentiment))

# see the results
print(df[['details', 'sentiment', 'confidence']].head())

# save
df.to_csv('finbert.csv', index=False)
