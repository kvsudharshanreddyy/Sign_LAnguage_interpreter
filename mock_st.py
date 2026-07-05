import logging
logger = logging.getLogger('mock_st')

class Mock:
    def __getattr__(self, name):
        def wrapper(*args, **kwargs):
            # print(f"Called st.{name}")
            if name == "columns":
                return [Mock() for _ in range(args[0])]
            if name == "tabs":
                return [Mock() for _ in range(len(args[0]))]
            return Mock()
        return wrapper
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

sys_mock = Mock()
import sys
sys.modules[__name__] = sys_mock
