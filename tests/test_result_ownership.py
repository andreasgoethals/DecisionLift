import subprocess

from decisionlift.results import ownership


def test_author_id_and_grants_come_from_outside_the_submission(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Same", "-c", "user.email=same@example.org",
                        "-c", "commit.gpgsign=false", *args], check=True)

    git("init", "-q")
    grants = tmp_path / ownership.GRANTS
    grants.parent.mkdir()
    grants.write_text('{"mine":[123]}')
    suite = tmp_path / "decisionlift/suites/s.yaml"
    suite.parent.mkdir(parents=True)
    suite.write_text("release_identities: {component_revisions: {reserved: pin}}")
    record = tmp_path / "results/s/B1/mine/D.json"
    record.parent.mkdir(parents=True)
    record.write_text("{}")
    git("add", ".")
    git("commit", "-qm", "base")
    record.write_text('{"score":1}')
    git("commit", "-qam", "same email")
    args = ["--base", "HEAD~1", "--user-id"]
    assert ownership.main(args + ["123"]) == 0
    assert ownership.main(args + ["456"]) == 1
    assert ownership.base_owners("HEAD")["reserved"] == set()
    grants.write_text('{"mine":[456]}')
    git("commit", "-qam", "self grant")
    assert ownership.main(["--base", "HEAD~2", "--user-id", "456"]) == 1
    assert ownership.main(args + ["123"]) == 1
