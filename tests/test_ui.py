from streamlit.testing.v1 import AppTest


def test_all_examples():
    app = AppTest.from_file("app.py", default_timeout=90).run()
    assert not app.exception and len(app.tabs) == 3
    for value in app.selectbox[0].options:
        app.selectbox[0].select(value).run()
        assert not app.exception and len(app.tabs) == 3
    if app.text_input:
        app.text_input[0].set_value("OCC").run()
        assert not app.exception
        app.text_input[0].set_value("bad").run()
        assert not app.exception and app.info
    if app.slider:
        app.slider[0].set_value(0).run()
        assert not app.exception
        for name in app.selectbox[1].options:
            app.selectbox[1].select(name).run()
            assert not app.exception
