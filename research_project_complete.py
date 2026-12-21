# Research Project: Impact of AI Tools on Programming Skills Among Students
# Classification + descriptive graphs + K-Means. Run: python research_project_complete.py

import os, re, warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                            confusion_matrix, classification_report)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

FILE = 'Impact of AI Tools on Programming Skills Among Students  (Responses).xlsx'
OUT = 'research_outputs'
os.makedirs(OUT, exist_ok=True)

# ---------- Load and clean ----------
df = pd.read_excel(FILE)
df.columns = df.columns.str.strip()
df = df.drop_duplicates().copy()
# remove private identifiers from analytical use (not used as predictors)

# Exact column names, with whitespace normalized
col = {c.strip(): c for c in df.columns}
def get_col(fragment):
    matches=[c for c in df.columns if fragment.lower() in c.strip().lower()]
    if not matches: raise KeyError(f'Cannot find column containing: {fragment}')
    return matches[0]

ai_status = get_col('Do you currently use AI tools for programming-related activities?')
experience = get_col('How many years of programming experience do you have?')
frequency = get_col('How frequently do you use AI tools for programming?')
duration = get_col('How long have you been using AI tools for programming?')
generation = get_col('How often do you ask AI tools to generate complete programs or solutions?')
explanation = get_col('How often do you use AI tools to explain programming concepts?')
verification = get_col('How often do you verify or test AI-generated code before using it?')
without_understanding = get_col('How often do you use AI-generated code without fully understanding it?')
dependency = get_col('I feel dependent on AI tools when solving programming problems.')
confidence_no_ai = get_col('If AI tools were unavailable, how confident would you be in solving programming problems independently?')
skill = [c for c in df.columns if 'How would you rate your overall programming skill?' in c][ -1 ]
target_col = get_col('AI tools have improved my programming productivity.')

# AI-user subset, binary target: Agree/Strongly Agree = 1, other valid responses = 0
users = df[df[ai_status].astype(str).str.strip().str.lower().eq('yes')].copy()
positive = {'agree','strongly agree'}
users['Target'] = users[target_col].astype(str).str.strip().str.lower().isin(positive).astype(int)
print('Total responses:', len(df), '| AI users:', len(users))
print('Target distribution:', users['Target'].value_counts().to_dict())

# ---------- Classification (four algorithms, stratified 5-fold OOF) ----------
predictors=[experience, frequency, duration, generation, explanation, verification,
            without_understanding, dependency, confidence_no_ai, skill]
X=users[predictors].copy(); y=users['Target']
# numeric 1-5 scales in the report; other predictors treated as categorical
numeric=[dependency, confidence_no_ai]
categorical=[c for c in predictors if c not in numeric]
preprocess=ColumnTransformer([
 ('num', Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),numeric),
 ('cat', Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),
                  ('onehot',OneHotEncoder(handle_unknown='ignore'))]),categorical)
])
models={
 'Logistic Regression': LogisticRegression(max_iter=2000, random_state=42),
 'Decision Tree': DecisionTreeClassifier(random_state=42),
 'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
 'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
}
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
results=[]; oof_preds={}; matrices={}
for name,model in models.items():
 pipe=Pipeline([('preprocess',preprocess),('model',model)])
 pred=cross_val_predict(pipe,X,y,cv=cv,method='predict')
 scores=cross_validate(pipe,X,y,cv=cv,scoring=['accuracy','precision','recall','f1'],return_train_score=False)
 cm=confusion_matrix(y,pred,labels=[0,1]); matrices[name]=cm; oof_preds[name]=pred
 results.append({'Algorithm':name,'OOF Accuracy':accuracy_score(y,pred),
  'OOF Precision':precision_score(y,pred,zero_division=0),
  'OOF Recall':recall_score(y,pred,zero_division=0),
  'OOF F1':f1_score(y,pred,zero_division=0),
  '5-fold Accuracy Mean':scores['test_accuracy'].mean(),
  'Accuracy SD':scores['test_accuracy'].std(),
  '5-fold F1 Mean':scores['test_f1'].mean(), 'F1 SD':scores['test_f1'].std()})
 print('\n',name,'\n',classification_report(y,pred,zero_division=0))
print('\nModel comparison table:')
res=pd.DataFrame(results).sort_values('OOF Accuracy',ascending=False)
print(res.to_string(index=False)); res.to_csv(os.path.join(OUT,'classification_comparison.csv'),index=False)

# Figure 6: OOF metric comparison
plt.figure(figsize=(10,6)); x=np.arange(len(res)); width=.2
for i,metric in enumerate(['OOF Accuracy','OOF Precision','OOF Recall','OOF F1']):
 plt.bar(x+i*width,res[metric],width,label=metric.replace('OOF ',''))
plt.xticks(x+width*1.5,res['Algorithm'],rotation=20,ha='right'); plt.ylabel('Score'); plt.ylim(0,1.05)
plt.title('Classification Algorithm Performance (Out-of-Fold Predictions)');plt.legend();plt.tight_layout()
plt.savefig(os.path.join(OUT,'figure6_classification_comparison.png'),dpi=300);plt.close()
# Save confusion matrices and figures
for name,cm in matrices.items():
 pd.DataFrame(cm,index=['Actual Non-positive','Actual Positive'],columns=['Predicted Non-positive','Predicted Positive']).to_csv(os.path.join(OUT,name.replace(' ','_')+'_confusion_matrix.csv'))
 fig,ax=plt.subplots(figsize=(5,4)); im=ax.imshow(cm)
 ax.set_xticks([0,1],['Non-positive','Positive']);ax.set_yticks([0,1],['Non-positive','Positive'])
 ax.set_xlabel('Predicted');ax.set_ylabel('Actual');ax.set_title(name+' Confusion Matrix')
 for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha='center',va='center')
 fig.tight_layout();fig.savefig(os.path.join(OUT,name.replace(' ','_')+'_confusion_matrix.png'),dpi=300);plt.close(fig)

# ---------- K-Means: ordinal codes, scaling, elbow & silhouette ----------
# Explicit ordinal mappings consistent with low-to-high coding; categorical ordinal options are mapped.
experience_map={'Less than 1 year':1,'1–2 years':2,'1-2 years':2,'2–3 years':3,'2-3 years':3,'3–5 years':4,'3-5 years':4,'More than 5 years':5}
frequency_map={'Rarely':1,'Once a week':2,'Occasionally':3,'Several times a week':4,'Once a day':5,'Several times a day':6}
duration_map={'Less than 3 months':1,'3–6 months':2,'3-6 months':2,'6–12 months':3,'1–2 years':4,'More than 2 years':5}
behaviour_map={'Never':1,'Rarely':2,'Sometimes':3,'Often':4,'Very often':5,'Always':5}
skill_map={'Beginner':1,'Basic':2,'Intermediate':3,'Advanced':4,'Expert':5}
cluster_df=pd.DataFrame(index=users.index)
cluster_df['Experience']=users[experience].map(experience_map)
cluster_df['AI frequency']=users[frequency].map(frequency_map)
cluster_df['Duration']=users[duration].map(duration_map)
cluster_df['Complete generation']=users[generation].map(behaviour_map)
cluster_df['Concept explanation']=users[explanation].map(behaviour_map)
cluster_df['Verification']=users[verification].map(behaviour_map)
cluster_df['Without understanding']=users[without_understanding].map(behaviour_map)
cluster_df['Dependency']=pd.to_numeric(users[dependency],errors='coerce')
cluster_df['Confidence without AI']=pd.to_numeric(users[confidence_no_ai],errors='coerce')
cluster_df['Skill']=users[skill].map(skill_map)
cluster_df=cluster_df.apply(pd.to_numeric,errors='coerce')
cluster_df=cluster_df.fillna(cluster_df.median()).fillna(0).astype(float)
scaler=StandardScaler(); Z=scaler.fit_transform(cluster_df)
ks=range(2,7); inertia=[]; silhouettes=[]; fitted={}
for k in ks:
 km=KMeans(n_clusters=k,random_state=42,n_init=10); labels=km.fit_predict(Z);fitted[k]=(km,labels)
 inertia.append(km.inertia_); silhouettes.append(silhouette_score(Z,labels))
metrics=pd.DataFrame({'K':list(ks),'Inertia':inertia,'Silhouette Score':silhouettes})
metrics.to_csv(os.path.join(OUT,'kmeans_evaluation.csv'),index=False);print('\nK-Means metrics:\n',metrics)
plt.figure(figsize=(7,5));plt.plot(list(ks),inertia,marker='o');plt.xlabel('Number of clusters (K)');plt.ylabel('Inertia');plt.title('K-Means Elbow Analysis');plt.tight_layout();plt.savefig(os.path.join(OUT,'figure7_elbow.png'),dpi=300);plt.close()
plt.figure(figsize=(7,5));plt.plot(list(ks),silhouettes,marker='o');plt.xlabel('Number of clusters (K)');plt.ylabel('Silhouette Score');plt.title('Silhouette Score by Number of Clusters');plt.tight_layout();plt.savefig(os.path.join(OUT,'figure8_silhouette.png'),dpi=300);plt.close()
# K=2 visualization via PCA
km,labels=fitted[2];pca=PCA(n_components=2,random_state=42);coords=pca.fit_transform(Z)
plt.figure(figsize=(7,5));
for cluster in np.unique(labels):
 plt.scatter(coords[labels==cluster,0],coords[labels==cluster,1],label=f'Cluster {cluster+1}')
plt.xlabel('PCA component 1');plt.ylabel('PCA component 2');plt.title('Two-Cluster K-Means Visualization Using PCA');plt.legend();plt.tight_layout();plt.savefig(os.path.join(OUT,'figure9_kmeans_pca.png'),dpi=300);plt.close()
cluster_df['Cluster']=labels+1
cluster_df.to_csv(os.path.join(OUT,'cluster_assignments_and_features.csv'))
profiles=cluster_df.groupby('Cluster').mean();sizes=cluster_df['Cluster'].value_counts().sort_index()
profiles.insert(0,'Size',sizes);profiles.insert(1,'Share %',sizes/len(cluster_df)*100)
profiles.to_csv(os.path.join(OUT,'kmeans_cluster_profiles.csv'));print('\nCluster profiles:\n',profiles)

# ---------- Descriptive figures corresponding to report figures 1-5 ----------
# Figure 1: AI-user vs non-user counts
counts=df[ai_status].astype(str).str.strip().value_counts()
plt.figure(figsize=(6,5));plt.bar(['AI users','Non-AI users'],[counts.get('Yes',0),counts.get('No',0)])
for i,v in enumerate([counts.get('Yes',0),counts.get('No',0)]):plt.text(i,v+1,str(v),ha='center')
plt.ylabel('Number of respondents');plt.title('Distribution of Respondents by Current AI Programming Tool Use');plt.tight_layout();plt.savefig(os.path.join(OUT,'figure1_ai_use.png'),dpi=300);plt.close()
# Multiple choice responses: count comma-separated options

def multi_counts(series):
 vals=[]
 for v in series.dropna().astype(str): vals.extend([x.strip() for x in v.split(',') if x.strip()])
 return pd.Series(vals).value_counts()
# Figure 2 AI tool usage
ai_tools=get_col('Which AI tools do you use for programming?')
tool_counts=multi_counts(users[ai_tools]);tool_counts.sort_values().plot(kind='barh',figsize=(8,6))
plt.xlabel('Number of AI users');plt.title('AI Programming Tools Reported by AI Users');plt.tight_layout();plt.savefig(os.path.join(OUT,'figure2_ai_tools.png'),dpi=300);plt.close()
# Figure 3 programming activities
activities=get_col('What do you mainly use AI tools for in programming?')
activity_counts=multi_counts(users[activities]);activity_counts.sort_values().plot(kind='barh',figsize=(9,7))
plt.xlabel('Number of AI users');plt.title('Main Programming Activities Supported by AI Tools');plt.tight_layout();plt.savefig(os.path.join(OUT,'figure3_activities.png'),dpi=300);plt.close()
# Figure 4 behaviors (summary percentages as report's thresholds)
fig4_labels=['Complete programs\n(Often/Very often)','Concept explanation\n(Sometimes or more)','Verification/testing\n(Sometimes or more)','Code without full understanding\n(Sometimes/Often)']
fig4_vals=[]
for s,allowed in [(generation,['Often','Very often']),(explanation,['Sometimes','Often','Very often']),(verification,['Sometimes','Often','Very often','Always']),(without_understanding,['Sometimes','Often'])]:
 fig4_vals.append(users[s].astype(str).str.strip().isin(allowed).sum()/len(users)*100)
plt.figure(figsize=(8,5));plt.bar(fig4_labels,fig4_vals)
for i,v in enumerate(fig4_vals):plt.text(i,v+1,f'{v:.1f}%',ha='center')
plt.ylabel('Percentage of AI users');plt.title('Selected AI-Assisted Programming Behaviors');plt.ylim(0,105);plt.tight_layout();plt.savefig(os.path.join(OUT,'figure4_behaviors.png'),dpi=300);plt.close()
# Figure 5 target response distribution
plt.figure(figsize=(7,5));users[target_col].astype(str).str.strip().value_counts().reindex(['Strongly Disagree','Disagree','Neutral','Agree','Strongly Agree']).plot(kind='bar')
plt.ylabel('Number of AI users');plt.title('Perceived Effect of AI Tools on Programming Productivity');plt.xticks(rotation=20);plt.tight_layout();plt.savefig(os.path.join(OUT,'figure5_productivity.png'),dpi=300);plt.close()

print('\nFinished. Files and graphs saved in:',OUT)
print('Note: Cross-validation metrics may differ slightly from report rounding or original run.')
