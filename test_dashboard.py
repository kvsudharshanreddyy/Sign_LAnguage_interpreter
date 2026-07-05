import sys
import mock_st

sys.modules['streamlit'] = mock_st

import config
from utils.model_manager import ModelManager
from pages.evaluation_dashboard import render_evaluation_dashboard

manager = ModelManager()
try:
    render_evaluation_dashboard(manager)
    print("Execution completed without Python exceptions.")
except Exception as e:
    import traceback
    traceback.print_exc()
