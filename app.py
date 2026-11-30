"""Compatible MRI TIFF upload and baseline inference."""
from pathlib import Path
import io
import hashlib
import numpy as np
import streamlit as st
import tifffile
import torch
from mri.pipeline import build_model,preprocess_pair
from mri.inference import sync_upload,predict_mask
from mri.reliability import validate_mri
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='MRI Segmentation Prototype',layout='wide')
st.title('MRI Segmentation Prototype')
st.warning('Research prototype with substantial false positives. Not suitable for diagnosis. Outputs mark predicted FLAIR abnormality, not confirmed tumor.')
st.write('Upload a registered three-channel TIFF: pre-contrast, FLAIR, post-contrast, in that order. Ordinary RGB photographs and arbitrary MRI screenshots are incompatible.')
@st.cache_resource
def load_model(checkpoint_name,checkpoint_version):
 model=build_model();model.load_state_dict(torch.load(ROOT/'models'/checkpoint_name,map_location='cpu',weights_only=True)['model_state']);model.eval();return model
upload=st.file_uploader('Three-sequence MRI TIFF',type=['tif','tiff'],max_upload_size=16)
if upload is None:st.stop()
try:
 with tifffile.TiffFile(io.BytesIO(upload.getvalue())) as file:
  if len(file.pages)!=1:raise ValueError('Only a single 2D slice is supported.')
  if file.pages[0].imagewidth>2048 or file.pages[0].imagelength>2048:raise ValueError('Maximum dimensions are 2048 × 2048.')
  if len(file.series)!=1:raise ValueError("Multiple image series are unsupported.")
  image=file.asarray()
 if image.ndim!=3 or image.shape[-1]!=3:raise ValueError('Expected H × W × 3 registered MRI sequences.')
 validate_mri(image)
 x,_=preprocess_pair(image,np.zeros(image.shape[:2],dtype=np.uint8))
except Exception as exc:
 st.error(f'Incompatible file: {exc}');st.stop()
model_choice=st.selectbox('Research model', ['Full-cohort: higher positive overlap, more false positives', 'Historical: lower positive overlap, fewer false positives'])
checkpoint_name='cohort_model.pt' if model_choice.startswith('Full-cohort') else 'historical_5patient.pt'
if checkpoint_name=='cohort_model.pt':
 st.warning('New test cohort: positive-slice Dice 0.677, but false positives on 43.5% of negative slices. This model is not a reliable detector.')
else:
 st.warning('Same test cohort: positive-slice Dice 0.311; false positives on 33.4% of negative slices. This older model also remains unreliable.')
sync_upload(st.session_state,hashlib.sha256(upload.getvalue()+checkpoint_name.encode()).hexdigest())
st.caption('Input checks cannot verify MRI modality, registration, scanner compatibility or clinical validity. Passing them does not establish that an image is supported.')
confirmed=st.checkbox('I confirm the channels contain pre-contrast, FLAIR and post-contrast MRI sequences.',key='confirmed_modalities')
if confirmed and st.button('Segment image'):
 try:
  st.session_state['prediction']=predict_mask(load_model(checkpoint_name,(ROOT/'models'/checkpoint_name).stat().st_mtime_ns),image)
 except (FileNotFoundError,RuntimeError,KeyError) as exc:
  st.error(f'Unable to load or run the model: {exc}')
if confirmed and 'prediction' in st.session_state:
 mask=st.session_state['prediction']
 gray=image[...,1].astype(np.float32);gray=(gray-gray.min())/max(float(np.ptp(gray)),1e-6)
 overlay=np.repeat(gray[...,None],3,axis=-1);overlay[mask>0]=.5*overlay[mask>0]+.5*np.array([1,0,0])
 left,right=st.columns(2);left.image(gray,caption='Original-resolution FLAIR')
 right.image(overlay,caption='Red: predicted abnormality · threshold 0.5')
 st.write(f'Predicted foreground: {int(mask.sum())} pixels at original resolution. This is not physical tumor area.')
 buffer=io.BytesIO();tifffile.imwrite(buffer,mask*255)
 st.download_button('Download predicted mask',buffer.getvalue(),'predicted_mask.tif','image/tiff',on_click='ignore')
