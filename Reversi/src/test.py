from src.main import *
from src.games.reversi.reversi_game import ReversiGame as Game
from src.coach import Coach
import pprint
from src.referee import Referee
from src.games.reversi.reversi_nnet import NNetWrapper as NNet
import numpy as np


if __name__ == '__main__':
    g = Game(8)
    g.init([[0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 0, 0, 0],
            [0, 0, -1, 1, 1, 0, 0, 0],
            [0, 0, 1, 0, 0, -1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0]])
    others=np.array([0,0,-5/7,5/7,-4/7,-1,4,0])
    board=g.get_current_state()
    nn=NNet(g,default_args)
    nn.load_checkpoint(default_args.checkpoint_folder, default_args.best_folder_file)
    pi, v = nn.predict(board, others)
        # print('PREDICTION TIME TAKEN : {0:03f}'.format(time.time()-start))
    print(v)