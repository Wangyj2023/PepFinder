from model.CNN import CNNModel
from model.RCNN import RCNNModel
from model.RNN_atten import RNN_attenModel
from model.Transformer import TransformerModel, peptide_tokenizer, encode_seq, w2i
import torch
import xgboost as xgb
import joblib
from des import BasicDes, Autocorrelation, CTD, PseudoAAC, AAComposition, QuasiSequenceOrder
from tqdm import tqdm
def prepare_pep(pep):
    seq_list = peptide_tokenizer(pep)
    encoded_seq = encode_seq(seq_list, 63, w2i)
    encoded_seq = [0] + encoded_seq
    peptide = pep
    a_peptide = {}
    AAC = AAComposition.CalculateAAComposition(peptide)
    DIP = AAComposition.CalculateDipeptideComposition(peptide)
    MBA = Autocorrelation.CalculateNormalizedMoreauBrotoAutoTotal(peptide, lamba=5)
    CCTD = CTD.CalculateCTD(peptide)
    QSO = QuasiSequenceOrder.GetSequenceOrderCouplingNumberTotal(peptide, maxlag=5)
    PAAC = PseudoAAC._GetPseudoAAC(peptide, lamda=5)
    APAAC = PseudoAAC.GetAPseudoAAC(peptide, lamda=5)
    Basic = BasicDes.cal_discriptors(peptide)

    TEM = [AAC,DIP,MBA,CCTD,QSO,PAAC,APAAC,Basic]
    for a in TEM:
        a_peptide.update(a)
    pep_pop = [v for k,v in a_peptide.items()]
    return torch.tensor(encoded_seq).unsqueeze(0).cuda(),[pep_pop]

def pred(pep):
    out = []
    data, pop = prepare_pep(pep)
    
    output = predictor["CNN"](data)
    predic = torch.max(output.data,0)[1].cpu().unsqueeze(0).item()
    out.append(predic)
    output = predictor["RCNN"](data)
    predic = torch.max(output.data, 0)[1].cpu().unsqueeze(0).item()
    out.append(predic)
    output = predictor["RNN_atten"](data)
    predic = torch.max(output[0].data, 0)[1].cpu().item()
    out.append(predic)
    output = predictor["Transformer"](data)
    predic = torch.max(output[0].data, 0)[1].cpu().item()
    out.append(predic)
    out.append(torch.tensor(predictor["rf_model"].predict(pop)).unsqueeze(0).item())
    out.append(torch.tensor(predictor["xgb_model"].predict(pop)).unsqueeze(0).item())
    return out
if __name__ == "__main__":
    predictor = {
        "CNN":CNNModel(),
        "RCNN":RCNNModel(),
        "RNN_atten":RNN_attenModel(),
        "Transformer":TransformerModel(),
    }
    for key in predictor.keys():
        key_name = key
        model_path = f"./Model_checkpoint/{key_name}_class/best_model.pth"
        predictor[key].load_state_dict(torch.load(model_path))
        predictor[key].cuda()
        predictor[key].eval()
    predictor["rf_model"] = joblib.load("./Model_checkpoint/rf_model.m")
    predictor["xgb_model"] = xgb.XGBClassifier()
    predictor["xgb_model"].load_model("./Model_checkpoint/xgb_bodel.m")
    def process_file(input_file, output_file):
        total_lines = sum(1 for line in open(input_file) if len(line.strip()) >= 6)
        with open(input_file, 'r') as rf, open(output_file, 'w') as wf:
            wf.write("seq,CNN,RCNN,RNN_atten,Transformer,Random_Forest,XGBoost\n")
            with tqdm(total=total_lines, desc='Processing', unit=' lines',position=2,leave=False) as pbar:
                for line in rf:
                    seq = line.strip()
                    out = pred(seq)
                    wf.write(f"{seq},{','.join(map(str, out))}\n")
                    pbar.update(1)
    process_file("test.seq", f"preadres.csv")
    
