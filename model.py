from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

BASE = Path(__file__).resolve().parent / 'data'
SOURCE = BASE / 'Bank Customer Churn Prediction.csv'
FEATURES = ['credit_score','country','gender','age','tenure','balance',
            'products_number','credit_card','active_member','estimated_salary','churn']

def prepare_data():
    df = pd.read_csv(SOURCE)
    if len(df) < 320:
        raise ValueError('Требуется не менее 320 строк.')
    train, test = df.iloc[:300].copy(), df.iloc[300:320].copy()
    train.to_excel(BASE / 'miniChurnModelling.xlsx', index=False)
    test.to_excel(BASE / 'Test1.xlsx', index=False)
    test.drop(columns='churn').to_excel(BASE / 'Churn_worc1.xlsx', index=False)
    test.drop(columns='gender').to_excel(BASE / 'Gender_worc1.xlsx', index=False)


def classify(train, work, truth, target='churn', k=20):
    cols = [c for c in FEATURES if c != target]
    for name, df, required in [('Обучающий',train,cols+[target]),('Рабочий',work,cols),('Контрольный',truth,cols+[target])]:
        missing = set(required+['customer_id'])-set(df.columns)
        if missing:
            raise ValueError(f'{name} набор: отсутствуют {sorted(missing)}')
        if df['customer_id'].isna().any() or df['customer_id'].duplicated().any():
            raise ValueError(f'{name} набор: некорректный customer_id')
    if set(train.customer_id) & set(work.customer_id):
        raise ValueError('Обучающие и рабочие записи пересекаются.')
    clean = train.dropna(subset=cols+[target]).drop_duplicates(subset=cols+[target])
    if work[cols].isna().any().any() or truth[target].isna().any():
        raise ValueError('В рабочих или контрольных данных есть пропуски.')
    if set(work.customer_id) != set(truth.customer_id):
        raise ValueError('Рабочая и контрольная таблицы должны содержать одинаковые ID.')
    truth = truth.set_index('customer_id').loc[work.customer_id]
    if not work[cols].reset_index(drop=True).equals(truth[cols].reset_index(drop=True)):
        raise ValueError('Признаки рабочих и контрольных данных различаются.')
    categorical = [c for c in ['country','gender'] if c in cols]
    numeric = [c for c in cols if c not in categorical]
    pre = ColumnTransformer([('numeric',MinMaxScaler(),numeric),
                             ('category',OneHotEncoder(handle_unknown='ignore',sparse_output=False),categorical)])
    model = Pipeline([('preprocess',pre),('knn',KNeighborsClassifier(n_neighbors=k))])
    X, y = clean[cols], clean[target]
    x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    model.fit(x_train,y_train)
    p = model.predict(x_test)
    validation = accuracy_score(y_test,p)
    validation_bal = balanced_accuracy_score(y_test,p)
    model.fit(X,y)
    pred = model.predict(work[cols])
    actual = truth[target].to_numpy()
    result = pd.DataFrame({'customer_id':work.customer_id.to_numpy(), 'Прогноз':pred, 'Фактический класс':actual, 'Совпадение':pred==actual})
    labels = list(model.classes_)
    cm = pd.DataFrame(confusion_matrix(actual,pred,labels=labels),index=[f'Факт: {x}' for x in labels],columns=[f'Прогноз: {x}' for x in labels])
    return dict(result=result, matrix=cm, accuracy=accuracy_score(actual,pred), balanced=balanced_accuracy_score(actual,pred), validation=validation, validation_bal=validation_bal, train_count=len(clean), holdout_count=len(x_test), work_count=len(work), predicted_counts=result['Прогноз'].value_counts(), features=len(model.named_steps['preprocess'].get_feature_names_out()), baseline=float(pd.Series(actual).value_counts(normalize=True).max()), majority_class=clean[target].mode().iloc[0], majority_accuracy=float((actual==clean[target].mode().iloc[0]).mean()))

if __name__ == '__main__':
    prepare_data()
    train=pd.read_excel(BASE/'miniChurnModelling.xlsx')
    truth=pd.read_excel(BASE/'Test1.xlsx')
    for target,file in [('churn','Churn_worc1.xlsx'),('gender','Gender_worc1.xlsx')]:
        r=classify(train,pd.read_excel(BASE/file),truth,target)
        print(target, {k:v for k,v in r.items() if k not in ['result','matrix']})
        print(r['matrix']); print(r['result'].to_string(index=False))
