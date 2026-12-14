import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import sys
from scipy.stats import pearsonr
from sklearn.feature_selection import VarianceThreshold

from log_code import setup_logging
logger=setup_logging('f_s')

def select_best_columns(X_train,X_test,y_train,y_test):
    try:
        logger.info(f'Before constant technique X_train columns: {X_train.columns},{X_train.shape}')


        logger.info(f'Before constant technique X_test columns: {X_test.columns},{X_test.shape}')

        #constant technique
        var_obj=VarianceThreshold(threshold=0.0)
        var_obj.fit(X_train)
        logger.info(f'columns to remove :{X_train.columns[~var_obj.get_support()]}')
        X_train=X_train.drop(['NPA Status_yeo_trim', 'NumberOfTime30-59DaysPastDueNotWorse_yeo_trim',
                              'NumberOfTimes90DaysLate_yeo_trim',
                              'NumberOfTime60-89DaysPastDueNotWorse_yeo_trim'],axis=1)

        X_test = X_test.drop(['NPA Status_yeo_trim', 'NumberOfTime30-59DaysPastDueNotWorse_yeo_trim',
                                'NumberOfTimes90DaysLate_yeo_trim',
                                'NumberOfTime60-89DaysPastDueNotWorse_yeo_trim'], axis=1)


        logger.info(f'After constant technique X_test columns: {X_train.columns},{X_train.shape}')
        logger.info(f'After constant technique X_test columns: {X_test.columns},{X_test.shape}')


        #quasi constant
        quasi_obj=VarianceThreshold(threshold=0.1)
        quasi_obj.fit(X_train)
        logger.info(f'columns to remove:{X_train.columns[~quasi_obj.get_support()]}')
        X_train=X_train.drop(['RevolvingUtilizationOfUnsecuredLines_yeo_trim', 'NumberOfDependents_replaced_yeo_trim'],axis=1)
        X_test=X_test.drop(['RevolvingUtilizationOfUnsecuredLines_yeo_trim', 'NumberOfDependents_replaced_yeo_trim'], axis=1)

        logger.info(f'After quasi constant technique X_test columns: {X_train.columns},{X_train.shape}')
        logger.info(f'After quasi constant technique X_test columns: {X_test.columns},{X_test.shape}')

        '''
        #correlation with hypothesis Testing 
       
        corr_p_values=[]
        for i in X_train.columns:
            values=pearsonr(X_train[i],y_train)
            corr_p_values.append(values)


        corr_p_values=np.array(corr_p_values)
        p_values=corr_p_values[:,1]
        plt.figure(figsize=(5,3))
        plt.title('Hypothesis testing')

        plt.xlabel('column names')
        plt.ylabel('P_values for Each Independent column')

        plt.bar(X_train.columns,p_values)

        plt.show()
        '''

        X_train=X_train.drop(['DebtRatio_yeo_trim'],axis=1)
        X_test=X_test.drop(['DebtRatio_yeo_trim'],axis=1)

        logger.info(f'After Hypothesis technique X_test columns: {X_train.columns},{X_train.shape}')
        logger.info(f'After Hypothesis technique X_test columns: {X_test.columns},{X_test.shape}')

        return X_train,X_test



    except Exception as e:
        er_type, er_msg = sys.exc_info()
        logger.info(f'Error in line no : {er_line.tb_lineno} : due to : {er_type} : reason : {er_msg}')
