from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import RandomOverSampler

from config import RANDOM_STATE, TEST_SIZE


def preprocess_data(df):
    # target column = last column
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # encode target labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # split before oversampling
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )

    # oversample only training data
    ros = RandomOverSampler(random_state=RANDOM_STATE)
    X_train_resampled, y_train_resampled = ros.fit_resample(X_train, y_train)

    return (
        X_train_resampled,
        X_test,
        y_train_resampled,
        y_test,
        label_encoder,
    )