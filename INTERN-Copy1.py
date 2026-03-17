#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install pandas numpy seaborn matplotlib klib dtale scikit-learn joblib pandas-profiling')


# In[2]:


import pandas as pd
import numpy as np
get_ipython().run_line_magic('matplotlib', 'inline')
#magic function in IPython  In[101]
import matplotlib.pyplot as plt     # is a collection of command style functions that make matplotlib work like MATLAB
import seaborn as sns


# In[3]:


df_train= pd.read_csv(r'D:\Train.csv')
df_test= pd.read_csv(r'D:\Test.csv')


# In[4]:


df_train.head()


# In[5]:


df_train.shape 


# In[7]:


df_train.isnull().sum()


# In[8]:


df_test.isnull().sum()


# In[9]:


df_train.info()


# In[10]:


df_train.describe()


# In[11]:


df_train['Item_Weight'].fillna(df_train['Item_Weight'].mean(),inplace=True)
df_test['Item_Weight'].fillna(df_train['Item_Weight'].mean(),inplace=True)


# In[12]:


df_train.isnull().sum()


# In[13]:


df_train['Outlet_Size'].fillna(df_train['Outlet_Size'].mode()[0],inplace=True)
df_test['Outlet_Size'].fillna(df_test['Outlet_Size'].mode()[0],inplace=True)


# In[14]:


df_train.isnull().sum()


# In[15]:


df_train.drop(['Item_Identifier','Outlet_Identifier'],axis=1,inplace=True)
df_test.drop(['Item_Identifier','Outlet_Identifier'],axis=1,inplace=True)


# In[16]:


df_train


# In[17]:


df_test


# In[19]:


from pandas_profiling import ProfileReport
profile = ProfileReport(df_train, title ="Pandas Profiling Report")


# In[20]:


profile


# In[21]:


import klib


# In[22]:


klib.dist_plot(df_train)


# In[31]:


klib.missingval_plot(df_train)


# In[32]:


klib.data_cleaning(df_train)


# In[33]:


klib.clean_column_names(df_train)


# In[34]:


df_train.info()


# In[35]:


df_train=klib.convert_datatypes(df_train)
df_train.info()


# In[36]:


klib.mv_col_handling(df_train)


# In[37]:


from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()


# In[38]:


df_train['item_fat_content']= le.fit_transform(df_train['item_fat_content'])
df_train['item_type']= le.fit_transform(df_train['item_type'])
df_train['outlet_size']= le.fit_transform(df_train['outlet_size'])
df_train['outlet_location_type']= le.fit_transform(df_train['outlet_location_type'])
df_train['outlet_type']= le.fit_transform(df_train['outlet_type'])


# In[39]:


X=df_train.drop('item_outlet_sales',axis=1)


# In[40]:


Y=df_train['item_outlet_sales']


# In[41]:


from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(X,Y, random_state=101, test_size=0.2)


# In[42]:


from sklearn.preprocessing import StandardScaler
sc= StandardScaler()


# In[43]:


X_train_std= sc.fit_transform(X_train)


# In[44]:


X_test_std= sc.transform(X_test)


# In[45]:


from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# In[46]:


from sklearn.linear_model import LinearRegression
lr= LinearRegression()


# In[47]:


lr.fit(X_train_std,Y_train)


# In[48]:


Y_pred_lr=lr.predict(X_test_std)


# In[49]:


r2_score(Y_test,Y_pred_lr)


# In[50]:


print(r2_score(Y_test,Y_pred_lr))
print(mean_absolute_error(Y_test,Y_pred_lr))
print(np.sqrt(mean_squared_error(Y_test,Y_pred_lr)))


# In[51]:


from sklearn.ensemble import RandomForestRegressor
rf= RandomForestRegressor()


# In[52]:


rf.fit(X_train_std,Y_train)


# In[53]:


Y_pred_rf= rf.predict(X_test_std)


# In[54]:


r2_score(Y_test,Y_pred_rf)


# In[55]:


print(r2_score(Y_test,Y_pred_rf))
print(mean_absolute_error(Y_test,Y_pred_rf))
print(np.sqrt(mean_squared_error(Y_test,Y_pred_rf)))


# In[ ]:




