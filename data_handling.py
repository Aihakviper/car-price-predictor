import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split


def load_data(path):
    
    return pd.read_csv(path)


try:
    data = load_data("train.csv")
    print("Data loaded successfully!")
except FileNotFoundError:
    print("Error: The file 'train.csv' was not found. Please check the file path.")
    
    
data.head(5)
# Separate target from predictors
y = data.price
x = data.drop(['price'], axis=1)

x_train,x_test,y_train,y_test = train_test_split(x,y,train_size=0.7,test_size=0.3,random_state=0)


#a function that get list of missing values categorical and NAN values
def feature_type(x):
    #getting list of missing data
    missing_values = [col for col in x.columns
                    if x[col].isnull().any()]
    #getting list of numerical data
    num_cols = [col for col in x.columns if x[col].dtype in ['int64', 'float64']]
    #getting list of categorical data
    missing_dtypes = [cols for cols in x.columns
            if x[cols].dtype == "object"]
    return num_cols , missing_dtypes
numerical_cols, categorical_cols = feature_type(data)


# Preprocessing for numerical data
numerical_transformer = SimpleImputer(strategy='median')

# Preprocessing for categorical data
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('oordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

# Bundle preprocessing for numerical and categorical data
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

