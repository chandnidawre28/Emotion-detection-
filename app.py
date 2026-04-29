import streamlit as st
import joblib


@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    mlb = joblib.load("label_binarizer.pkl")
    return model, tfidf, mlb

model, tfidf, mlb = load_artifacts()


st.set_page_config(page_title="Emotion Detection from Text", layout="centered")

st.title("🔮 Emotion Detection from Text")
st.write("Type any sentence and detect the underlying emotions using ML.")

st.markdown("---")

# User Input
text = st.text_area("✍️ Enter your text:", height=150)


def clean_emotion_output(raw_labels):
    """
    Fix corrupted label binarizer output.
    Example: ['h','a','p','p','y'] → 'happy'
    Example: [',','a','h','p','y'] → 'happy'
    """

 
    labels = [l for l in raw_labels if l not in ["", ",", " "]]

    #
    if len(labels) > 0 and all(len(l) == 1 for l in labels):
        merged = "".join(labels)

    
        merged = "".join(dict.fromkeys(merged))

        return [merged]

 
    return labels



if st.button("🔍 Detect Emotion"):
    if text.strip() == "":
        st.warning("Please enter some text!")
    else:
        try:
            # Transform input text
            vector = tfidf.transform([text])

            # Model prediction
            prediction = model.predict(vector)

            # Convert to labels
            raw_output = mlb.inverse_transform(prediction)
            raw_list = list(raw_output[0])

            # FIX labels
            final_labels = clean_emotion_output(raw_list)

            # Display
            if len(final_labels) == 0:
                st.error("No emotion detected 🤔")
            else:
                st.success("🎉 **Detected Emotions:**")
                for emo in final_labels:
                    st.markdown(f"- **{emo}**")

        except Exception as e:
            st.error("⚠ Error occurred during prediction.")
            st.code(str(e))
