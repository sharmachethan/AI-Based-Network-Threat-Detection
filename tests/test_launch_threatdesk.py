import hashlib
import json
import socket
from unittest.mock import Mock
import pytest
from src import launch_threatdesk as app


@pytest.fixture
def files(tmp_path,monkeypatch):
    monkeypatch.delenv("NETWORK_MODEL_PATH",raising=False)
    for f in ["src/api.py","src/dashboard.py","web/index.html","src/pages/1_Drift_Monitor.py",
              "src/pages/2_Drift_History.py",app.MODEL,app.SPEC]:
        path=tmp_path/f
        path.parent.mkdir(parents=True,exist_ok=True)
        path.touch()
    model_hash=hashlib.sha256(b"").hexdigest()
    spec=json.dumps({"features":dict.fromkeys(range(78)),"smoothing":{"pseudocount_per_category":.5},
                     "provenance":{"model_sha256":model_hash}}).encode()
    (tmp_path/app.SPEC).write_bytes(spec)
    monkeypatch.setattr(app,"MODEL_SHA",model_hash)
    monkeypatch.setattr(app,"SPEC_SHA",hashlib.sha256(spec).hexdigest())
    return tmp_path


def test_valid(files):
    app.artifacts(files)


@pytest.mark.parametrize("name",[app.MODEL,app.SPEC])
def test_changed_files(files,name):
    (files/name).write_bytes(b"changed")
    with pytest.raises(RuntimeError,match="differs"):
        app.artifacts(files)


def test_override(files,monkeypatch):
    monkeypatch.setenv("NETWORK_MODEL_PATH","other.joblib")
    with pytest.raises(RuntimeError,match="overrides"):
        app.artifacts(files)


def test_missing(files):
    (files/app.SPEC).unlink()
    with pytest.raises(RuntimeError,match="Missing"):
        app.artifacts(files)


def test_occupied_port():
    with socket.socket() as s:
        s.bind((app.HOST,0))
        s.listen()
        with pytest.raises(RuntimeError,match="unavailable"):
            app.free_port(s.getsockname()[1])


def test_dependency_check(tmp_path,monkeypatch):
    (tmp_path/"requirements.txt").write_text("example==1.0")
    monkeypatch.setattr(app.packages,"version",lambda name:"2.0")
    with pytest.raises(RuntimeError,match="example"):
        app.dependencies(tmp_path)


def test_exited():
    with pytest.raises(RuntimeError,match="exited"):
        app.check_alive([("API",Mock(poll=lambda:1))])


def test_startup_failure_cleanup(monkeypatch):
    process=Mock()
    process.poll.return_value=None
    monkeypatch.setattr(app.subprocess,"Popen",Mock(return_value=process))
    monkeypatch.setattr(app,"wait_ready",Mock(side_effect=RuntimeError("timeout")))
    browser=Mock()
    monkeypatch.setattr(app.webbrowser,"open",browser)
    with pytest.raises(RuntimeError,match="timeout"):
        app.run()
    browser.assert_not_called()
    process.send_signal.assert_called_once()
    process.wait.assert_called_once()


def test_health_body(monkeypatch):
    from io import BytesIO
    def response(url,timeout):
        r=BytesIO(b'{"status":"unhealthy"}')
        r.geturl=lambda:url
        r.status=200
        return r
    monkeypatch.setattr(app.HTTP,"open",response)
    assert not app.ready(app.API+"/health","api")


def test_default_dashboard_only(monkeypatch):
    browser = Mock()
    monkeypatch.setattr(app, "webbrowser", browser)
    app.open_interfaces()
    browser.open.assert_called_once_with(app.UI)
    browser.open_new_tab.assert_not_called()


def test_three_tabs(monkeypatch):
    browser = Mock()
    monkeypatch.setattr(app, "webbrowser", browser)
    app.open_interfaces(demo=True)
    assert [c.args[0] for c in browser.open_new_tab.call_args_list] == [
        app.UI, app.API + "/console/", app.API + "/docs"]
    browser.open.assert_not_called()


def test_demo_no_browser(monkeypatch):
    browser = Mock()
    monkeypatch.setattr(app, "webbrowser", browser)
    app.open_interfaces(demo=True, no_browser=True)
    assert not browser.mock_calls


def test_continue_after_browser_failure(monkeypatch, capsys):
    tabs = Mock(side_effect=[OSError("unavailable"), False, True])
    monkeypatch.setattr(app.webbrowser, "open_new_tab", tabs)
    app.open_interfaces(demo=True)
    assert tabs.call_count == 3
    output = capsys.readouterr().out
    assert app.UI in output and "/console/" in output and "/docs" not in output


def test_demo_waits_for_swagger(monkeypatch):
    checks = []
    monkeypatch.setattr(app.subprocess, "Popen", Mock())
    monkeypatch.setattr(app, "shutdown", Mock())
    monkeypatch.setattr(app, "wait_ready", lambda _, url, kind: checks.append(url))
    launch = Mock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(app, "open_interfaces", launch)
    with pytest.raises(KeyboardInterrupt):
        app.run(demo=True)
    assert checks[-2:] == [app.API + "/docs", app.API + "/openapi.json"]
    launch.assert_called_once_with(demo=True, no_browser=False)
