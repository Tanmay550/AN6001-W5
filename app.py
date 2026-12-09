import joblib
import gradio as gr
model = joblib.load('/content/model(1).pkl')
cv = joblib.load('/content/cv(1).pkl')
def predict(q):
  q = cv.transform([q])
  result = model.predict(q)[0]
  return result
iface = gr.Interface(fn=predict, inputs="text", outputs="text")
iface.launch(server_name = "0.0.0.0")
