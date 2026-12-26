import subprocess

from decisionlift.results import ownership


def test_author_id_and_grants_come_from_outside_the_submission(monkeypatch, git_workspace):
    monkeypatch.chdir(git_workspace)

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Same", "-c", "user.email=same@example.org",
                        "-c", "commit.gpgsign=false", *args], check=True)

    git("init", "-q")
    grants = git_workspace / ownership.GRANTS
    grants.parent.mkdir()
    grants.write_text('{"mine":[123]}')
    suite = git_workspace / "decisionlift/suites/s.yaml"
    suite.parent.mkdir(parents=True)
    suite.write_text("release_identities: {component_revisions: {reserved: pin}}")
    record = git_workspace / "results/s/B1/mine/D.json"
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


def test_batch_change_cannot_hide_a_dataset_deletion(monkeypatch, git_workspace):
    from decisionlift.results import score_batches

    monkeypatch.chdir(git_workspace)

    def commit(*names):
        folder = git_workspace / "results/s/B1/mine"
        folder.mkdir(parents=True, exist_ok=True)
        score_batches.publish(folder, {name: b"{}" for name in names})
        subprocess.run(["git", "add", "results"], check=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                        "-c", "commit.gpgsign=false", "commit", "-qm", "batch"], check=True)

    subprocess.run(["git", "init", "-q"], check=True)
    (git_workspace / ".gitattributes").write_text("@scores.json -text\n")
    commit("alpha", "beta")
    commit("alpha", "beta", "gamma")
    assert not ownership.ownership_problems(ownership.changes_between("HEAD~1", "HEAD"), {"mine"})
    commit("alpha", "gamma")
    errors = ownership.ownership_problems(ownership.changes_between("HEAD~1", "HEAD"), {"mine"})
    assert len(errors) == 1 and "never deletes" in errors[0]
