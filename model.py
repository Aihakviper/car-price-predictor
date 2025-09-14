from sklearn import ensemble
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from data_handling import preprocessor,x_test,x_train,y_test,y_train,pd



#defining a model
model = XGBRegressor(
    random_state=42, verbosity=0,
    colsample_bytree= 1.0, 
    learning_rate = 0.1, max_depth = 3,
    n_estimators = 200, subsample = 1.0
)




# Bundle preprocessing and modeling code in a pipeline
my_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                              ('model', model)
                             ])

# Preprocessing of training data, fit model 
my_pipeline.fit(x_train, y_train)

# Preprocessing of validation data, get predictions
preds = my_pipeline.predict(x_test)

# Evaluate the model
score = mean_absolute_error(y_test, preds)
print('MAE:', score)

# Loading the competition's test data
test_data = pd.read_csv('test.csv') # Make sure this file is in your working directory


# Use your best model to make predictions on the test set
test_preds = my_pipeline.predict(test_data)



