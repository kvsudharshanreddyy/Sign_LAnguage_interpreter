import streamlit as st
import config
from utils.model_manager import ModelManager
from pages.evaluation_dashboard import render_evaluation_dashboard

manager = ModelManager()
render_evaluation_dashboard(manager)
