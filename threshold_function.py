import pandas as pd
import numpy as np
# import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from sklearn.linear_model import LogisticRegression


def Brute_Force(df):

    if df is None:
        return "N/A"
    
    errors = []
    candidates_in_sample = sorted(df['SalePrice'].unique())

    for t in candidates_in_sample:
        pred = df['SalePrice'] > t
        err = (pred != df['Over_3_Months']).mean()
        errors.append(err)

    idx = np.argmin(errors)
    threshold = candidates_in_sample[idx]

    return threshold


def ROC(df):

    if df is None:
        return "N/A"
    
    fpr = []
    tpr = []
    thresholds = []

    fpr, tpr, thresholds = roc_curve(
                                        y_true = df["Over_3_Months"],
                                        y_score = df["SalePrice"]
                                    )
    
    J = tpr - fpr
    idx = np.argmax(J)
    threshold = thresholds[idx].astype(int)

    return threshold


def Change_Point_Detection(df):

    if df is None:
        return "N/A"
    
    df = df.sort_values('SalePrice').reset_index(drop=True)
    df['Over_3_Months_INT'] = df['Over_3_Months'].astype(int)

    Pre_Means = []
    Post_Means = []
    Gaps = []

    for i in range(1, len(df)-1):
        Pre_Mean = df['Over_3_Months_INT'].iloc[:i].mean().round(2)
        Post_Mean = df['Over_3_Months_INT'].iloc[i:].mean().round(2)
        Gap = (Post_Mean - Pre_Mean).round(2)

        Pre_Means.append(Pre_Mean)
        Post_Means.append(Post_Mean)
        Gaps.append(Gap)

    idx = np.argmax(Gaps)
    threshold = df['SalePrice'][idx]

    return threshold


def Logistic_Regression(df):
    '''
    Use 0.5 as decision boundary, threshold = -(intercept/coef)
    '''
    if df is None:
        return "N/A"
    
    df['Over_3_Months_INT'] = df['Over_3_Months'].astype(int)
    
    X = df[['SalePrice']]
    y = df['Over_3_Months_INT']

    model = LogisticRegression()
    model.fit(X, y)

    a = model.coef_[0][0]
    b = model.intercept_[0]

    threshold = (- (b / a)).round(0).astype(int)

    return threshold


