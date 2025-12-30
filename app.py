import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# load  the model
model=load_model('next_word_lstm.h5')

# load the tokenizer
with open('tokenizer.pickle','rb') as handle:
  tokenizer=pickle.load(handle)

#function to predict the next word
def predict_next_word(model,tokenizer,text,max_sequence_len):
  token_list=tokenizer.texts_to_sequences([text])[0]
  if len(token_list)>=max_sequence_len:
    token_list=token_list[-(max_sequence_len-1)] #ensure the sequence length matches max_sequence_len
  token_list=pad_sequences([token_list],maxlen=max_sequence_len-1)

  predicted=model.predict(token_list,verbose=0)
  predicted_word_index=np.argmax(predicted,axis=1)

  for word, index in tokenizer.word_index.items():
    if index==predicted_word_index:
      return word
  return None

  #streamlit app
st.set_page_config(page_title="Next Word Predictor", page_icon="📜")

st.title("📜 Next Word Prediction (Hamlet)")
st.write(
    "This app predicts the **next word** using an LSTM/GRU language model trained on Shakespeare's *Hamlet*."
)

input_text = st.text_input("Enter text", value="To be or not to be")


if st.button("Predict Next Word"):
  max_sequence_len=model.input_shape[1] + 1
  next_word = predict_next_word(model,tokenizer,input_text, max_sequence_len)
  st.success(f"**Next word:** {next_word}")

st.markdown("---")
st.caption(
    "Model: LSTM/GRU | Tokenizer-based word-level language model | Temperature sampling enabled"
)
