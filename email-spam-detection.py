# Email-Spam-Classifire 




# 1 data gethring 


import numpy as np
import pandas as pd




df = pd.read_csv("Email-Spam-Classifire/spam.csv", encoding='latin1')
print(df)
 
# df = pd.read_csv("spam.csv", encoding='latin1')      
print(df.shape) 

print(df.describe())

print(df.info())




# 2 data cleaning



print(df.info())

df.drop(columns=['Unnamed: 2','Unnamed: 3', 'Unnamed: 4'],inplace=True)

print(df)



name=df.rename(columns={'v1':'target','v2':'text'},inplace=True)



print(df.sample(4))


# encoding Data  

from sklearn.preprocessing import LabelEncoder

encoder=LabelEncoder()

df['target']=encoder.fit_transform(df['target'])



print(df)


# missing value find

null=df.isnull().sum()

print(null)


# check for duplicated value

duplicat = df.duplicated().sum()

print(duplicat)


df=df.drop_duplicates(keep='first')

print(df.duplicated().sum())





# 3 EDA(Exploritry Data Analysis)



value=df['target'].value_counts()
print(value)

# visualization

import matplotlib.pyplot as plt


# plt.pie(df['target'].value_counts(),labels=('ham','spam'),autopct="%0.2f")
# plt.show()



import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
# add column

df['num of character']=df['text'].apply(len)
print(df)


df['num of words'] = df['text'].apply(lambda x:len (nltk.word_tokenize(x)))
print(df)

df['num of sentence'] = df['text'].apply(lambda x:len(nltk.sent_tokenize(x)))
print(df)



print(df[['num of character','num of words','num of sentence']].describe())

# ham
print(df[df['target']==0] [['num of character','num of words','num of sentence']].describe())

# spam
print(df[df['target']==1] [['num of character','num of words','num of sentence']].describe())


# visualizatiopn

# import seaborn as sns 

# plt.figure(figsize=(10,6))
# sns.histplot(df[df['target']==0]['num of character']) # ham
# sns.histplot(df[df['target']==1]['num of character'],color='red')  # spam 
# plt.show()


# plt.figure(figsize=(10,6))
# sns.histplot(df[df['target']==0]['num of words'])  # ham
# sns.histplot(df[df['target']==1]['num of words'],color='red') # spam
# plt.show()



# plt.figure(figsize=(10,6))
# sns.histplot(df[df['target']==0]['num of sentence'])  # ham
# sns.histplot(df[df['target']==1]['num of sentence'],color='red') # spam
# plt.show()



# sns.pairplot(df ,hue='target')
# plt.show()



# sns.heatmap(df.corr())
# plt.show()




# 4 DATA Preprocessing (text preprocessing)


# lower case 
# tokenization
#  removing special character
# removing stop words and punctuation
# stemming

# nltk.download('stopwords')

from nltk .stem.porter import PorterStemmer
ps = PorterStemmer()
from nltk.corpus import stopwords
import string

def transform_text(text):
    text = text.lower()              
    text = nltk.word_tokenize(text)

    y=[]
    for i in text:
        if i.isalnum():
            y.append(i)
    
    
    text=y [:]
    y.clear()

    for i in text:
        if i not in stopwords.words ('english') and i not in string.punctuation :
             y.append(i)



    text=y [:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))


    return " ".join(y)
          
print(transform_text('I see the letter B on my car'))


print(df['text'][37])

# add new column 

df['transforms_text'] = df['text'].apply(transform_text)

print(df.head())


# from wordcloud import WordCloud

# wc= WordCloud(width=500,height=500,min_font_size=10,background_color='white')


# # this for spam masseage

# spam_wc=wc.generate(df[df['target'] == 1]['transforms_text'].str.cat(sep=" "))

# plt.figure(figsize=(10,10))
# plt.imshow(spam_wc)
# plt.axis('off')
# plt.show()


# #  this is for ham massesge

# ham_wc=wc.generate(df[df['target'] == 0 ]['transforms_text'].str.cat(sep=" "))


# plt.figure(figsize=(10,10))
# plt.imshow(ham_wc)
# plt.axis('off')
# plt.show()




# MODEL BUILDING    

from sklearn.feature_extraction .text import CountVectorizer,TfidfVectorizer

tfidf = TfidfVectorizer(max_features=3000)
x = tfidf.fit_transform(df['transforms_text']).toarray()



print(x.shape)

y=df['target'].values

print(y)


from sklearn.model_selection import train_test_split

x_train ,x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=2)


from sklearn.naive_bayes import BernoulliNB,MultinomialNB,GaussianNB
from sklearn.metrics import accuracy_score,confusion_matrix,precision_score

gnb=GaussianNB()
mnb=MultinomialNB()
bnb=BernoulliNB()


gnb.fit(x_train,y_train)

y_pred1=gnb.predict(x_test)

print(accuracy_score(y_test,y_pred1))

print(confusion_matrix(y_test,y_pred1))

print(precision_score(y_test,y_pred1))




mnb.fit(x_train,y_train)

y_pred2=mnb.predict(x_test)

print(accuracy_score(y_test,y_pred2))

print(confusion_matrix(y_test,y_pred2))

print(precision_score(y_test,y_pred2))




bnb.fit(x_train,y_train)

y_pred3=bnb.predict(x_test)

print(accuracy_score(y_test,y_pred3))

print(confusion_matrix(y_test,y_pred3))

print(precision_score(y_test,y_pred3))


print(y_pred3)

import pickle
print(pickle.dump(tfidf,open('vectorizer.pkl','wb')))
print(pickle.dump(mnb,open('model.pkl','wb')))





