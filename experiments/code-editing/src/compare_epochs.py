from distill_pilot import *
out = Path("large")
model = Model("L")
coder = Coder(model)
net = SearchStudent().to(DEVICE)
val = json.loads((out/"split.json").read_text())["val"]
test = (HERE/"inputs/test.txt").read_text().splitlines()[:32]
db = Images()
db.zip.close()
db.zip = zipfile.ZipFile(HERE/"inputs/correction/train.zip")
db.cores = json.loads(zlib.decompress((HERE/"inputs/correction/train_predictions.z").read_bytes()))
for epoch in (10,20):
    net.load_state_dict(torch.load(out/f"student{epoch}.pt", map_location=DEVICE, weights_only=True))
    evaluate(model, coder, net, db, val, out/f"val_predicted_{epoch}", True)
    evaluate(model, coder, net, Images(), test, out/f"test32_{epoch}")
