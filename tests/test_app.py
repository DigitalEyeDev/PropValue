"""Tests for the Streamlit app, run in-process with AppTest (no browser).  Run:  python -m pytest"""
import pytest
from streamlit.testing.v1 import AppTest

APP = "../app.py"  # relative to this test file


def open_page(page=None):
    at = AppTest.from_file(APP, default_timeout=30).run()
    if page:
        at.switch_page(page).run()
    assert not at.exception
    return at


@pytest.mark.parametrize("page", [None, "app_pages/predict.py", "app_pages/model_info.py", "app_pages/insights.py"])
def test_every_page_loads(page):
    open_page(page)


def test_valid_prediction_shows_price():
    at = open_page("app_pages/predict.py")
    at.button(key="submit").click().run()
    assert not at.exception
    assert not at.error
    assert at.metric[0].label == "Estimated asking price"
    assert at.metric[0].value.startswith("Rs ")


def test_invalid_input_shows_error_not_crash():
    at = open_page("app_pages/predict.py")
    at.number_input(key="total_sqft").set_value(500)
    at.selectbox(key="bhk").select(3)
    at.button(key="submit").click().run()
    assert not at.exception
    assert "too small" in at.error[0].value
    assert not at.metric  # no price shown for invalid input


def test_rare_location_shows_warning():
    at = open_page("app_pages/predict.py")
    at.selectbox(key="location").select("1st Block BEL Layout")
    at.selectbox(key="bhk").select(3)
    at.number_input(key="total_sqft").set_value(1500)
    at.button(key="submit").click().run()
    assert not at.exception
    assert any("less reliable" in w.value for w in at.warning)
