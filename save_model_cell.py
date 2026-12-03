# Paste as the LAST cell of your notebook (after the final svclassifier.fit(...))
import pickle
with open('loan_model.pkl', 'wb') as f:
    pickle.dump({'preprocessor': preprocessor, 'model': svclassifier}, f)

from google.colab import files
files.download('loan_model.pkl')
