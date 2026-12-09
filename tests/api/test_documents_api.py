"""/documents endpoints over the real app, with the fake encoder and a temp storage folder."""
NOTES = b"Photosynthesis happens in the chloroplast. Sunlight drives the reaction."


def upload(client, name="notes.txt", content=NOTES):
    return client.post("/documents/upload", files={"file": (name, content, "text/plain")})


def test_upload_list_delete_lifecycle(client):
    response = upload(client)
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "notes.txt"
    assert body["num_chunks"] == 1

    listed = client.get("/documents").json()["documents"]
    assert [d["doc_id"] for d in listed] == [body["doc_id"]]

    assert client.delete(f"/documents/{body['doc_id']}").status_code == 200
    assert client.get("/documents").json()["documents"] == []
    assert client.delete(f"/documents/{body['doc_id']}").status_code == 404


def test_upload_rejects_an_unsupported_extension(client):
    response = upload(client, name="virus.exe", content=b"MZ")
    assert response.status_code == 400
    assert ".pdf" in response.json()["detail"]


def test_delete_dot_dot_cannot_wipe_the_parent_folder(client, hermetic_settings):
    upload(client)  # makes sure the storage folder exists, like in real use
    sentinel = hermetic_settings.parent / "precious.txt"
    sentinel.write_text("do not delete me")

    # "%2E%2E" is how a browser or curl --path-as-is sends ".."; the router decodes it to a doc_id
    response = client.delete("/documents/%2E%2E")

    assert response.status_code == 404
    assert sentinel.exists()
    assert len(client.get("/documents").json()["documents"]) == 1