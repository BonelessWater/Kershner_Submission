import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler

def train_ols_model(X, y):
    """
    Train an OLS regression model using statsmodels.
    
    Args:
        X (pd.DataFrame): Feature matrix.
        y (pd.Series or array-like): Target variable.
    
    Returns:
        Fitted statsmodels OLS model.
    """
    X_with_const = sm.add_constant(X)
    model = sm.OLS(y, X_with_const).fit()
    return model

def evaluate_model(model, X, y):
    """
    Evaluate a regression model with Mean Squared Error, R^2, and Mean Absolute Error.
    
    Args:
        model: Fitted model (statsmodels or similar).
        X (pd.DataFrame): Feature matrix.
        y (pd.Series or array-like): Target variable.
        
    Returns:
        tuple: (MSE, R^2, MAE)
    """
    X_with_const = sm.add_constant(X)
    predictions = model.predict(X_with_const)
    mse = mean_squared_error(y, predictions)
    r2 = r2_score(y, predictions)
    mae = mean_absolute_error(y, predictions)
    return mse, r2, mae

def train_ridge_model(X, y, alpha=1.0):
    """
    Train a Ridge regression model using scikit-learn.
    
    Args:
        X (pd.DataFrame or np.ndarray): Feature matrix.
        y (pd.Series or np.ndarray): Target variable.
        alpha (float): Regularization strength.
        
    Returns:
        tuple: (fitted Ridge model, StandardScaler instance)
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = Ridge(alpha=alpha)
    model.fit(X_scaled, y)
    return model, scaler

def train_lasso_model(X, y, alpha=1.0):
    """
    Train a Lasso regression model using scikit-learn.
    
    Args:
        X (pd.DataFrame or np.ndarray): Feature matrix.
        y (pd.Series or np.ndarray): Target variable.
        alpha (float): Regularization strength.
        
    Returns:
        tuple: (fitted Lasso model, StandardScaler instance)
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = Lasso(alpha=alpha)
    model.fit(X_scaled, y)
    return model, scaler

def train_elasticnet_model(X, y, alpha=1.0, l1_ratio=0.5):
    """
    Train an ElasticNet regression model using scikit-learn.
    
    Args:
        X (pd.DataFrame or np.ndarray): Feature matrix.
        y (pd.Series or np.ndarray): Target variable.
        alpha (float): Regularization strength.
        l1_ratio (float): The mixing parameter between Lasso (l1) and Ridge (l2).
        
    Returns:
        tuple: (fitted ElasticNet model, StandardScaler instance)
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio)
    model.fit(X_scaled, y)
    return model, scaler
