import streamlit as st
import pandas as pd
from model import BASE, prepare_data, classify

st.set_page_config(page_title='ЛР № 6 — классификация KNN', layout='wide')
st.title('Классификация клиентов банка методом KNN')
st.caption('Лабораторная работа № 6 · локальное веб-приложение · Python и Streamlit')
mode = st.radio('Задача классификации', ['Отток клиентов','Пол клиента'], horizontal=True)
target = 'churn' if mode == 'Отток клиентов' else 'gender'
workfile = 'Churn_worc1.xlsx' if target=='churn' else 'Gender_worc1.xlsx'
try:
    if not all((BASE/f).exists() for f in ['miniChurnModelling.xlsx','Test1.xlsx',workfile]):
        prepare_data()
    train = pd.read_excel(BASE/'miniChurnModelling.xlsx')
    work = pd.read_excel(BASE/workfile)
    truth = pd.read_excel(BASE/'Test1.xlsx')
except Exception as exc:
    st.error(f'Ошибка чтения данных: {exc}')
    st.stop()

with st.expander('Исходные данные', expanded=False):
    st.write('Обучающая таблица:',len(train),'строк')
    st.dataframe(train.head(10),hide_index=True)
    st.write('Рабочая таблица:',len(work),'строк')
    st.dataframe(work,hide_index=True)
st.write('**Обучение:** первые 300 записей; контроль: записи 301–320. '
         'Для внутренней оценки используется разбиение 80/20, затем модель обучается на всей обучающей выборке.')
k=st.slider('Количество ближайших соседей (K)',1,40,20)
if st.button('Выполнить классификацию',type='primary'):
    try:
        st.session_state['output']=(target,k,classify(train,work,truth,target,k))
    except Exception as exc:
        st.error(f'Ошибка классификации: {exc}')
        st.session_state.pop('output',None)
output=st.session_state.get('output')
if output and output[:2]==(target,k):
    r=output[2]
    st.subheader('Результаты классификации')
    a,b,c,d=st.columns(4)
    a.metric('Accuracy (внутренняя проверка)',f"{r['validation']:.1%}")
    b.metric('Accuracy (20 записей)',f"{r['accuracy']:.1%}")
    c.metric('Верных прогнозов',f"{r['result']['Совпадение'].sum()} / {r['work_count']}")
    if target=='churn':
        d.metric('Прогнозируемый отток',int(r['predicted_counts'].get(1,0)))
    else:
        d.metric('Прогноз Female',int(r['predicted_counts'].get('Female',0)))
    st.caption(f"Обучающих записей после очистки: {r['train_count']}; признаков после кодирования: {r['features']}; K = {k}.")
    st.write(f"Сбалансированная точность на 20 записях: {r['balanced']:.1%}. "
             f"Точность константного прогноза класса большинства обучающей выборки ({r['majority_class']}): {r['majority_accuracy']:.1%}.")
    left,right=st.columns([1,1])
    with left:
        st.write('**Матрица ошибок**')
        st.dataframe(r['matrix'])
    with right:
        st.write('**Распределение прогнозов**')
        st.bar_chart(r['predicted_counts'].rename('Количество'))
    st.write('**Сопоставление прогнозов и истинных классов**')
    st.dataframe(r['result'],hide_index=True)
    st.download_button('Скачать результаты CSV',r['result'].to_csv(index=False).encode('utf-8-sig'),f'results_{target}.csv','text/csv')
