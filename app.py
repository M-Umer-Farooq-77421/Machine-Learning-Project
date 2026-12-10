from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title='PowerCo | Customer Analytics', page_icon='⚡', layout='wide')
ROOT = Path(__file__).resolve().parent
@st.cache_data
def load():
    c = pd.read_csv(ROOT / 'client_data.csv')
    p = pd.read_csv(ROOT / 'price_data.csv', parse_dates=['price_date'])
    c['Status'] = c.churn.map({0:'Retained',1:'Churned'})
    c['Gas'] = c.has_gas.map({'t':'Yes','f':'No'})
    for col in ['date_activ','date_end','date_renewal','date_modif_prod']:
        c[col] = pd.to_datetime(c[col], errors='coerce')
    return c,p
c,p = load()
colors = {'Retained':'#168A88','Churned':'#E76F51'}
st.sidebar.title('⚡ PowerCo Analytics')
page = st.sidebar.radio('Navigation',['Overview','Churn analysis','Consumption','Pricing','Customer profile','Correlation','Data quality'])
st.sidebar.header('Customer filters')
status = st.sidebar.multiselect('Customer status',sorted(c.Status.dropna().unique()),default=sorted(c.Status.dropna().unique()))
gas = st.sidebar.multiselect('Gas subscription',sorted(c.Gas.dropna().unique()),default=sorted(c.Gas.dropna().unique()))
lo,hi = int(c.num_years_antig.min()),int(c.num_years_antig.max())
tenure = st.sidebar.slider('Tenure (years)',lo,hi,(lo,hi))
d = c[c.Status.isin(status)&c.Gas.isin(gas)&c.num_years_antig.between(*tenure)].copy()
st.title('PowerCo | '+page)
st.caption('Exploratory analysis • Historical customer and electricity pricing data • No predictive models')
if d.empty:
    st.warning('No customers match the selected filters.'); st.stop()
def chart(fig):
    fig.update_layout(template='plotly_white',margin=dict(l=20,r=20,t=45,b=20))
    st.plotly_chart(fig,use_container_width=True)
def rate(col):
    a=d.groupby(col,dropna=False).churn.agg(['mean','size']).reset_index(); a['Churn rate (%)']=a['mean']*100
    return a
if page=='Overview':
    a,b,e,f=st.columns(4)
    a.metric('Customers',f'{len(d):,}'); b.metric('Churn rate',f'{d.churn.mean():.1%}'); e.metric('Retained',f'{(d.churn==0).sum():,}'); f.metric('Average annual consumption',f'{d.cons_12m.mean():,.0f}')
    a,b=st.columns(2)
    with a: chart(px.pie(d,names='Status',hole=.6,color='Status',color_discrete_map=colors,title='Customer retention'))
    with b: chart(px.bar(rate('num_years_antig'),x='num_years_antig',y='Churn rate (%)',hover_data=['size'],title='Churn by tenure'))
    chart(px.histogram(d,x='num_years_antig',color='Status',color_discrete_map=colors,title='Customer tenure distribution',barmode='group'))
elif page=='Churn analysis':
    st.metric('Observed churn rate',f'{d.churn.mean():.2%}')
    col=st.selectbox('Compare churn by',['Gas','num_years_antig','nb_prod_act','channel_sales','origin_up'])
    a=rate(col); chart(px.bar(a,x=col,y='Churn rate (%)',hover_data=['size'],title='Churn rate by customer segment')); st.dataframe(a[[col,'size','Churn rate (%)']],hide_index=True)
    st.caption('Segment rates are descriptive, not causal. Small segments may have unstable rates.')
elif page=='Consumption':
    col=st.selectbox('Consumption variable',['cons_12m','cons_gas_12m','cons_last_month','forecast_cons_12m'])
    cap=st.checkbox('Limit chart to 99th percentile',True); v=d[d[col]<=d[col].quantile(.99)] if cap else d
    chart(px.histogram(v,x=col,color='Status',color_discrete_map=colors,barmode='overlay',opacity=.65,title='Consumption distribution'))
    chart(px.box(v,x='Status',y=col,color='Status',color_discrete_map=colors,title='Consumption by churn status'))
    st.dataframe(d.groupby('Status')[col].describe())
elif page=='Pricing':
    q=p[p.id.isin(d.id)].copy(); fields=[x for x in p if x.startswith('price_') and x!='price_date']
    if q.empty: st.warning('No matching price records.'); st.stop()
    dates=st.date_input('Pricing date range',(q.price_date.min().date(),q.price_date.max().date()),min_value=q.price_date.min().date(),max_value=q.price_date.max().date())
    if len(dates)!=2: st.info('Select both dates.'); st.stop()
    q=q[q.price_date.between(pd.Timestamp(dates[0]),pd.Timestamp(dates[1]))]
    selected=st.multiselect('Price variables',fields,default=fields[:3]); st.metric('Matching price records',f'{len(q):,}')
    if selected and not q.empty:
        monthly=q.groupby('price_date')[selected].mean().reset_index(); chart(px.line(monthly,x='price_date',y=selected,markers=True,title='Average price over time'))
        avg=q.groupby('id')[selected].mean().reset_index().merge(d[['id','Status']],on='id'); field=st.selectbox('Compare customer-average price',selected); chart(px.box(avg,x='Status',y=field,color='Status',color_discrete_map=colors,title='Customer-average price by churn status'))
    st.caption('Fixed and variable prices have different scales; select comparable variables for clearer charts.')
elif page=='Customer profile':
    col=st.selectbox('Customer attribute',['num_years_antig','nb_prod_act','net_margin','margin_net_pow_ele','pow_max','forecast_discount_energy'])
    chart(px.histogram(d,x=col,color='Status',color_discrete_map=colors,title='Customer attribute distribution'))
    chart(px.box(d,x='Status',y=col,color='Status',color_discrete_map=colors,title='Customer attribute by churn status'))
    years=d.assign(Activation_year=d.date_activ.dt.year).groupby('Activation_year').size().reset_index(name='Customers'); chart(px.bar(years,x='Activation_year',y='Customers',title='Customers by activation year'))
    st.caption('Sales channel and origin codes are anonymised in the source data.')
elif page=='Correlation':
    nums=d.select_dtypes('number'); cols=st.multiselect('Numerical variables',list(nums),default=['churn','cons_12m','cons_gas_12m','net_margin','num_years_antig','pow_max','forecast_cons_12m','margin_net_pow_ele'])
    if len(cols)>=2: chart(px.imshow(nums[cols].corr(),text_auto='.2f',zmin=-1,zmax=1,color_continuous_scale='RdBu_r',title='Pearson correlation'))
    else: st.info('Select at least two variables.')
    st.caption('Correlation does not establish causation.')
else:
    source=st.radio('Dataset',['Filtered customers','Original customers','Original prices'],horizontal=True); t={'Filtered customers':d,'Original customers':c.drop(columns=['Status','Gas']),'Original prices':p}[source]
    a,b,e=st.columns(3); a.metric('Rows',f'{len(t):,}'); b.metric('Missing cells',f'{t.isna().sum().sum():,}'); e.metric('Duplicate rows',f'{t.duplicated().sum():,}')
    st.dataframe(pd.DataFrame({'Type':t.dtypes.astype(str),'Missing':t.isna().sum(),'Unique':t.nunique()})); st.dataframe(t.describe(include='all').astype(str)); st.dataframe(t.head(100)); st.download_button('Download selected dataset',t.to_csv(index=False),'powerco_data.csv','text/csv')
st.sidebar.caption(f'{len(d):,} of {len(c):,} customers selected')
