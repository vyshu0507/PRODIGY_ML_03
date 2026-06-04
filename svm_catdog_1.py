# ─────────────────────────────────────────────────────────────
# SVM Cat vs Dog Classifier — Complete Runnable Code
# ─────────────────────────────────────────────────────────────
# SETUP:
#   1. Download dataset:
#        kaggle competitions download -c dogs-vs-cats
#        unzip dogs-vs-cats.zip
#        unzip train.zip -d data/train
#
#   2. Install packages:
#        pip install scikit-learn scikit-image matplotlib seaborn numpy opencv-python tqdm joblib
#
#   3. Run:
#        python svm_catdog.py
# ─────────────────────────────────────────────────────────────

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, learning_curve, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc,
                             precision_recall_curve)
from tqdm import tqdm
import joblib
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# CONFIG  ← change paths here
# ─────────────────────────────────────────────────────────────
TRAIN_DIR   = "data/train"        # folder with cat.0.jpg, dog.0.jpg ...
IMG_SIZE    = (64, 64)
MAX_IMAGES  = 4000                # 2000 cats + 2000 dogs (increase for better accuracy)
MODEL_PATH  = "svm_catdog.pkl"
OUTPUT_DIR  = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# HOG Feature Extraction
# ─────────────────────────────────────────────────────────────
def extract_hog_features(img_path, size=IMG_SIZE):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, size)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    features = hog(
        img_gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys'
    )
    return features

def load_dataset(train_dir, max_images=MAX_IMAGES):
    files = os.listdir(train_dir)
    cats = [f for f in files if f.startswith('cat')][:max_images // 2]
    dogs = [f for f in files if f.startswith('dog')][:max_images // 2]

    X, y = [], []
    print(f"Loading {len(cats)} cat images...")
    for fname in tqdm(cats, desc="Cats"):
        feats = extract_hog_features(os.path.join(train_dir, fname))
        if feats is not None:
            X.append(feats)
            y.append(0)  # 0 = Cat

    print(f"Loading {len(dogs)} dog images...")
    for fname in tqdm(dogs, desc="Dogs"):
        feats = extract_hog_features(os.path.join(train_dir, fname))
        if feats is not None:
            X.append(feats)
            y.append(1)  # 1 = Dog

    return np.array(X), np.array(y)

# ─────────────────────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────────────────────
print("\n Loading dataset...")
X, y = load_dataset(TRAIN_DIR)
print(f"Dataset loaded: {X.shape[0]} images, {X.shape[1]} HOG features each")

# ─────────────────────────────────────────────────────────────
# Split & Scale
# ─────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# ─────────────────────────────────────────────────────────────
# Train SVM
# ─────────────────────────────────────────────────────────────
print("\n Training SVM (RBF kernel, C=10)...")
svm = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
svm.fit(X_train_sc, y_train)
print("Training complete!")

joblib.dump({'model': svm, 'scaler': scaler}, MODEL_PATH)
print(f"Model saved -> {MODEL_PATH}")

# ─────────────────────────────────────────────────────────────
# Evaluate
# ─────────────────────────────────────────────────────────────
y_pred = svm.predict(X_test_sc)
y_prob = svm.predict_proba(X_test_sc)[:, 1]
acc    = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=['Cat','Dog'], output_dict=True)

print(f"\n{'='*55}")
print(f"  TEST ACCURACY : {acc * 100:.2f}%")
print(f"{'='*55}")
print(classification_report(y_test, y_pred, target_names=['Cat','Dog']))

cv_scores = cross_val_score(svm, X_train_sc, y_train, cv=5)
print(f"5-Fold CV : {cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}%")
print(f"CV Scores : {[round(s*100,2) for s in cv_scores]}")

# ─────────────────────────────────────────────────────────────
# ROC / PR Curve Data
# ─────────────────────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc     = auc(fpr, tpr)
precision, recall, _ = precision_recall_curve(y_test, y_prob)

# ─────────────────────────────────────────────────────────────
# Kernel Comparison
# ─────────────────────────────────────────────────────────────
kernels, kernel_accs = ['linear','poly','rbf','sigmoid'], []
print("\n Comparing kernels...")
for k in kernels:
    m = SVC(kernel=k, C=10, probability=True, random_state=42)
    m.fit(X_train_sc, y_train)
    a = accuracy_score(y_test, m.predict(X_test_sc)) * 100
    kernel_accs.append(a)
    print(f"  {k:10s}: {a:.2f}%")

# ─────────────────────────────────────────────────────────────
# PCA for Visualization
# ─────────────────────────────────────────────────────────────
pca   = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(scaler.transform(X))

# ─────────────────────────────────────────────────────────────
# Learning Curve
# ─────────────────────────────────────────────────────────────
train_sizes, train_scores, val_scores = learning_curve(
    SVC(kernel='rbf', C=10, gamma='scale', random_state=42),
    X_train_sc, y_train,
    train_sizes=np.linspace(0.1, 1.0, 8),
    cv=5, scoring='accuracy', n_jobs=-1
)

# ─────────────────────────────────────────────────────────────
# Plot All Graphs
# ─────────────────────────────────────────────────────────────
BG_DARK    = '#0D1117'
BG_PANEL   = '#161B22'
GRID_COLOR = '#21262D'
TITLE_C    = '#E6EDF3'
LABEL_C    = '#8B949E'
CAT_C      = '#58A6FF'
DOG_C      = '#FF7B72'
GREEN_C    = '#3FB950'
YELLOW_C   = '#D29922'

def style_ax(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(BG_PANEL)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID_COLOR)
    ax.tick_params(colors=LABEL_C, labelsize=9)
    ax.xaxis.label.set_color(LABEL_C)
    ax.yaxis.label.set_color(LABEL_C)
    if title:  ax.set_title(title, color=TITLE_C, fontsize=12, fontweight='bold', pad=10)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID_COLOR, linewidth=0.6, alpha=0.7)

fig = plt.figure(figsize=(20, 22))
fig.patch.set_facecolor(BG_DARK)
gs  = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.38)

# 1. Confusion Matrix
ax1 = fig.add_subplot(gs[0, 0])
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues',
            xticklabels=['Cat','Dog'], yticklabels=['Cat','Dog'], ax=ax1,
            linewidths=1, linecolor=GRID_COLOR,
            annot_kws={'size':16,'weight':'bold','color':'white'},
            cbar_kws={'shrink':0.8})
ax1.set_facecolor(BG_PANEL)
ax1.tick_params(colors=LABEL_C)
ax1.set_xlabel('Predicted', color=LABEL_C)
ax1.set_ylabel('Actual', color=LABEL_C)
ax1.set_title('Confusion Matrix', color=TITLE_C, fontsize=12, fontweight='bold', pad=10)
ax1.collections[0].colorbar.ax.tick_params(colors=LABEL_C)

# 2. ROC Curve
ax2 = fig.add_subplot(gs[0, 1])
style_ax(ax2, 'ROC Curve', 'False Positive Rate', 'True Positive Rate')
ax2.plot(fpr, tpr, color=CAT_C, lw=2.5, label=f'AUC = {roc_auc:.3f}')
ax2.plot([0,1],[0,1], color=LABEL_C, lw=1.2, linestyle='--', label='Random')
ax2.fill_between(fpr, tpr, alpha=0.15, color=CAT_C)
ax2.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TITLE_C)
ax2.set_xlim([0,1]); ax2.set_ylim([0,1.02])

# 3. Precision-Recall
ax3 = fig.add_subplot(gs[0, 2])
style_ax(ax3, 'Precision-Recall Curve', 'Recall', 'Precision')
ax3.plot(recall, precision, color=DOG_C, lw=2.5)
ax3.fill_between(recall, precision, alpha=0.15, color=DOG_C)
pr_auc = auc(recall[::-1], precision[::-1])
ax3.text(0.5, 0.15, f'PR-AUC = {pr_auc:.3f}', color=DOG_C, fontsize=11,
         ha='center', fontweight='bold',
         bbox=dict(facecolor=BG_DARK, edgecolor=DOG_C, alpha=0.7, boxstyle='round,pad=0.4'))
ax3.set_xlim([0,1]); ax3.set_ylim([0,1.05])

# 4. PCA Scatter
ax4 = fig.add_subplot(gs[1, 0:2])
style_ax(ax4, 'PCA Feature Space (2D Projection)', 'PC1', 'PC2')
ax4.scatter(X_pca[y==0,0], X_pca[y==0,1], c=CAT_C, alpha=0.4, s=18, label='Cat', edgecolors='none')
ax4.scatter(X_pca[y==1,0], X_pca[y==1,1], c=DOG_C, alpha=0.4, s=18, label='Dog', edgecolors='none')
ax4.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TITLE_C, markerscale=2)
exp = pca.explained_variance_ratio_
ax4.text(0.98, 0.98, f'Variance: PC1={exp[0]*100:.1f}%, PC2={exp[1]*100:.1f}%',
         transform=ax4.transAxes, color=LABEL_C, fontsize=8, ha='right', va='top')

# 5. Learning Curve
ax5 = fig.add_subplot(gs[1, 2])
style_ax(ax5, 'Learning Curve', 'Training Samples', 'Accuracy')
tr_m = train_scores.mean(axis=1); tr_s = train_scores.std(axis=1)
va_m = val_scores.mean(axis=1);   va_s = val_scores.std(axis=1)
ax5.plot(train_sizes, tr_m, 'o-', color=GREEN_C, lw=2, label='Train', markersize=5)
ax5.fill_between(train_sizes, tr_m-tr_s, tr_m+tr_s, alpha=0.15, color=GREEN_C)
ax5.plot(train_sizes, va_m, 'o-', color=CAT_C, lw=2, label='Validation', markersize=5)
ax5.fill_between(train_sizes, va_m-va_s, va_m+va_s, alpha=0.15, color=CAT_C)
ax5.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TITLE_C)
ax5.set_ylim([0.5, 1.05])

# 6. Kernel Comparison
ax6 = fig.add_subplot(gs[2, 0])
style_ax(ax6, 'Kernel Comparison', 'Kernel', 'Accuracy (%)')
bars6 = ax6.bar(kernels, kernel_accs,
                color=[LABEL_C, YELLOW_C, GREEN_C, DOG_C],
                edgecolor=BG_DARK, width=0.55)
for b, v in zip(bars6, kernel_accs):
    ax6.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
             f'{v:.1f}%', ha='center', color=TITLE_C, fontsize=9, fontweight='bold')
ax6.set_ylim([50, max(kernel_accs)+6])

# 7. Per-Class Metrics
ax7 = fig.add_subplot(gs[2, 1])
style_ax(ax7, 'Per-Class Metrics', 'Class', 'Score (%)')
x = np.arange(2); w = 0.25
pr_v = [report['Cat']['precision']*100, report['Dog']['precision']*100]
re_v = [report['Cat']['recall']*100,    report['Dog']['recall']*100]
f1_v = [report['Cat']['f1-score']*100,  report['Dog']['f1-score']*100]
b1 = ax7.bar(x-w, pr_v, w, label='Precision', color=CAT_C,   edgecolor=BG_DARK)
b2 = ax7.bar(x,   re_v, w, label='Recall',    color=DOG_C,   edgecolor=BG_DARK)
b3 = ax7.bar(x+w, f1_v, w, label='F1-Score',  color=GREEN_C, edgecolor=BG_DARK)
for bars in [b1, b2, b3]:
    for b in bars:
        ax7.text(b.get_x()+b.get_width()/2, b.get_height()+1,
                 f'{b.get_height():.1f}', ha='center', color=TITLE_C, fontsize=7.5, fontweight='bold')
ax7.set_xticks(x); ax7.set_xticklabels(['Cat','Dog'], color=LABEL_C)
ax7.set_ylim([0, 115])
ax7.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TITLE_C, fontsize=8)

# 8. Cross Validation
ax8 = fig.add_subplot(gs[2, 2])
style_ax(ax8, '5-Fold Cross Validation', 'Fold', 'Accuracy (%)')
fold_c = [CAT_C if s >= cv_scores.mean() else DOG_C for s in cv_scores]
bars8  = ax8.bar([f'Fold {i+1}' for i in range(5)], cv_scores*100,
                  color=fold_c, edgecolor=BG_DARK, width=0.55)
ax8.axhline(cv_scores.mean()*100, color=GREEN_C, lw=2, linestyle='--',
            label=f'Mean: {cv_scores.mean()*100:.1f}%')
for b in bars8:
    ax8.text(b.get_x()+b.get_width()/2, b.get_height()+0.2,
             f'{b.get_height():.1f}%', ha='center', color=TITLE_C, fontsize=9, fontweight='bold')
ax8.set_ylim([50, 105])
ax8.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, labelcolor=TITLE_C)

# 9. Summary Panel
ax9 = fig.add_subplot(gs[3, :])
ax9.set_facecolor(BG_PANEL)
for sp in ax9.spines.values(): sp.set_edgecolor(GRID_COLOR)
ax9.set_xticks([]); ax9.set_yticks([])
ax9.set_title('Model Summary', color=TITLE_C, fontsize=12, fontweight='bold', pad=10)
stats = [
    ('Algorithm',       'SVM (RBF Kernel)'),
    ('Test Accuracy',   f'{acc*100:.2f}%'),
    ('ROC-AUC',         f'{roc_auc:.3f}'),
    ('CV Mean +/- Std', f'{cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}%'),
    ('Cat Precision',   f'{report["Cat"]["precision"]*100:.1f}%'),
    ('Dog Precision',   f'{report["Dog"]["precision"]*100:.1f}%'),
    ('Cat Recall',      f'{report["Cat"]["recall"]*100:.1f}%'),
    ('Dog Recall',      f'{report["Dog"]["recall"]*100:.1f}%'),
    ('Cat F1-Score',    f'{report["Cat"]["f1-score"]*100:.1f}%'),
    ('Dog F1-Score',    f'{report["Dog"]["f1-score"]*100:.1f}%'),
    ('Support Vectors', str(svm.n_support_.sum())),
    ('C / Gamma',       '10 / scale'),
]
for i, (lbl, val) in enumerate(stats):
    col = i % 4; row = i // 4
    xp = col * 0.25 + 0.25 * 0.05
    yp = 1.0 - row * (1.0/3) - 0.15
    ax9.text(xp, yp,        lbl + ':', color=LABEL_C, fontsize=10, transform=ax9.transAxes, va='top')
    ax9.text(xp, yp - 0.22, val,       color=GREEN_C, fontsize=12, fontweight='bold', transform=ax9.transAxes, va='top')

fig.suptitle('SVM Cat vs Dog Classifier — Complete Output Report',
             color=TITLE_C, fontsize=16, fontweight='bold', y=0.998)

out_path = os.path.join(OUTPUT_DIR, 'svm_report.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=BG_DARK)
plt.show()
print(f"\nReport saved -> {out_path}")

# ─────────────────────────────────────────────────────────────
# Predict a Single New Image
# ─────────────────────────────────────────────────────────────
def predict_image(img_path):
    saved = joblib.load(MODEL_PATH)
    model, sc = saved['model'], saved['scaler']
    feats = extract_hog_features(img_path)
    if feats is None:
        print("Could not read image.")
        return
    feats = sc.transform(feats.reshape(1, -1))
    pred  = model.predict(feats)[0]
    prob  = model.predict_proba(feats)[0]
    label = "Dog" if pred == 1 else "Cat"
    conf  = max(prob) * 100
    print(f"\nPrediction : {label}")
    print(f"Confidence : {conf:.1f}%")
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    plt.title(f"{label}  ({conf:.1f}%)", fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'prediction.png'), dpi=120)
    plt.show()

# Uncomment below to test on your own image:
# predict_image("path/to/your/image.jpg")
