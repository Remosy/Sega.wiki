# 概览
只依赖于attention mechanisms注意力机制，transformer的优势在于并行度更好，并且有更少的训练时间。

**attention mechanism**：neural architecture 的一部分，能够dynamically 提亮输入(NLP里是一串文本elements)数据相关的特征. attention mechanism 可以直接用在raw input or 更高维的信息 representation.

**结论：**：将循环层RNN换成了多头注意力encoder-decoder结构。

**导言：** RNN结构是把序列从左向右的计算，句子中是一个一个字进行。隐藏层是ht, 过去隐藏层ht-1和当前位置信息t，RNN的核心在于将过去的信息放在隐藏层中一点点往前。

- 问题一，是时序的方法是没办法并行，必须要保证之前的ht-1输入完成了才能继续下去。
- 问题二，因为过去太久之前的信息没办法保留下来，如果要保留就必须要更大的Ht来保存历史信息，内存开销大。Attention可以并行，完全的attention可以很好提高效率。

**相关工作：** transformer优势在一层能将所有的序列看到，而卷积要看到间隔较远的像素需要多层的卷积。卷积优势在有多个通道，每个通道相当于不同的机制，我们设计了多头注意力机制来实现这个效果。

# 模型：

序列模型会使用encoder和decoder结构，将输入输入信号转化为z来代表，是一次性做的encoder，一个z代表一个输入一一对应，encoder这一步是将Input转化为机器学习能够理解的向量。有了z之后decoder输出y（输入和输出是可以不一样长的），是一个一个的进行生成的，叫做auto-regression自回归, 当有yn的时候yn-1时刻的结果都会拿到，就是说当前时刻的结果会由之前结果影响，之前时刻的输出也会成为当前时刻的输入。

## Encoder
输入：将输入embedding为向量，需要加入位置编码。N个编码器层，transformer block。每个层由两个子层，每个子层的输出是LayerNorm(x + Sublayer(x)), 为了保证残差的操作可行，每个输出的维度都为512。
Encoder中的注意力运用：输入在input encoding之后，均等的分成KQV，KQV都是自己本身，这就是自注意机制。也就是说KQV都是相同的维度的，输出本质就是Value的加权和，所以输出就是输入的加权和，权重来自自己本身和其他向量的相似度。权重由Q和K的相似度也就是自己的相似度决定。

## Decoder
是一个自回归模型，每一个输出都会成为下次解码器的输入，decoder的结构同样使用的是多层，有两个子层，解码器进入的第一个子层是一个masked多头注意力模块。因为注意力机制会把整个序列看到，而输出不应该看到之后的情况，所有会将之后的序列遮住，保证训练和预测行为的一致。

## Shifted right 一个个往后移

## Attention在output decoder中的应用：

在解码器的输入是长度不同，但是维度与输入相似的向量。其中第二个注意力层的操作中，Q来自解码器mask attention的输出，K和V是来自编码器的K和V， encode的K和V长度和decoder的Q的长度是可以不同的，注意力机制的本质就是value的加权和，权重由encoder的K和decoder的Q决定，其本质是在在encoder的value中取decoder需要的，更关注的value。

## LayerNorm vs Batchnorm 

Batchnorm是对每个特征在一个batch中做均值0方差1是将batch融合，训练的时候时小批量的mean,var, 而最后要inference时计算全局的均值方差。

LayerNorm是对一个batch，也就是自己，一个样本做均值0方差1。在transformer和RNN是三维度的，还有序列。Laynorm用的多的原因是每个样本也就是每个seq的长度不同，如果使用的是Batchnorm计算均值和方差是针对不同长度seq的，当推理的是更长没见过的seq时候，使用全局的mean和var可能效果不好。而Laynorm使用的是当前样本的mean和var，均值和方差只和当前样本相关效果会更加稳定。

# 模型模块：

## Attention 注意力层：

注意力层的作用是将query和key-value层匹配起来，最后output是由values的加权和得到，所以输出的维度会和value一致。其中，这个加权的weight是不同，是根据value对应的key和当前查询的query的相似度决定的，相似度公式在不同注意力机制中不同。当query和这个key很接近，那么这个Key对应的于其附近的value就会更大些。

Transformer中的注意力机制中的相似度是通过，点乘计算的query和key的维度是一致的但是长度可以不同，再除以根号key维度，再加上softmax，之后的结果就是[0,1]的weight值作用到value作为attention的结果。Q是n*dk, K是m*dk，V是m*dv。我的理解是Value相当于卷积网络中的某一小部分特征，代表的含义是一个眼睛或者头发，通过Q和K的匹配得到当前这个输入与哪个卷积核更接近，接近的给他更高权重。其中除以根号Dk的原因是避免dk过大导致点积之后值过大，从而导致softmax之后的结果会拉的很大，大的值会由更大的权重而小的值会有更小的权重。由于模型的Loss计算想要得到效果就是期望的目标有更高的得分，由此收的差不多了会让模型的梯度就会偏小，训练偏小。

其中mask Attention体现在softmax之前，把Q和K点积结果的当前t时刻之后的序列数据隐藏掉，做法是把点积结果一个很小值。由于Q是全部的序列数据，在计算点积的时候会把全部的序列都用来计算，这来encoder中不合理由此需要加入mask机制。

## Multi-head attention 多头注意力机制

将QKV的维度映射到不同的低纬并行的做之后的注意力计算，在并到一起为最后输出，transformer是用的h为8。Linear线性层作用就是将矩阵投影到低纬度，像是卷积中的多个卷积通道。这样的还有作用是引入可学习的W来优化，如果没有W，结果就是完全由Q和K的相似度来决定。Wo来对多个head合并的结果做线性降维，每个head是将QKV与各自的W做降维，这里有4个W可以学习参数，其中QK的W维度相同，V和Output的W维度相同。实现代码中，特征维度为512，4个W都是相同维度的，dv = dk = dmodel / 8

Feed-forward 网络，使用一个mlp线性层加一个relu，这个对每个位置分别在做线性操作。X是一个512维度的向量，W1是将向量投影到2048，W2是将relu之后的结果再投影回512。 是卷积操作，权重是一样的。

## Transformer和RNN的区别：

两者都是用到了时序信息，transformer使用的注意力层直接将全局的信息整合，再进入mlp得到需要的特征，而RNN是通过将上一个时刻的输出和当前时刻的输入一起加入线性层来利用时序的信息。

## Embedding 

将输入和输出的token转换为512维度的模型能够使用的向量。在softmax之前也会有个线性层也需要个embedding, 三个embedding层是公用权重的。同时权重也要乘根号512（模型维度）。原因是要把每个人向量airtoling学成1，使权重变小，乘上这个之后保证能和positional encoding的scale上差不多。

## Position encoding

原因：因为注意力机制是没有利用顺序信息的，attention只关注与Q与K的相似度，当输入据的顺序打乱的时候，输出的结果只会改变顺序不会改变值。
方法： 将位置信息用周期不一样的sin cos函数转化为512维度的位置向量，直接与embedding之后的结果相加。位置的向量是[-1, 1]，embedding之后的向量乘根号d之后的值域也[-1, 1]

## Label smoothing:
不要把正确设置为1，而是设置为0.95或者0.9。

## Transformer的意义

让bert去训练大模型能够让别的任务也能适用，就像是CNN，大模型能够让其他任务也收益。Transformer能打通所有任务，很有意义。人对世界的认知时多模态的，用transformer能够都能够能利用。为什么attenton为什么没有利用位置信息反而能够赢rnn和cnn。

# 代码部分

## Attention 注意力

（Tensor）.masked_fill(mask = 0, 0.001)是将mask等于0的部分转为0.001
输入维度query为 b, h, F, d_k，在attention中，d_k为64。Softmax的是最后一个维度，用来计算乘Value的比例。Dropout会直接把softmax的数值置为0, 用于正则化。

## Multi-attention 多头注意力

先将512维度的QKV向量通过一次（512，512）的全连接。之后再通过矩阵计算一次性做完8次attention之后通过transpose将h这个维度移动到-2位置保持位置不变做拼接，变回512维度，最后通过一个线性层输出结果。contiguous的作用是断掉拷贝之间的联系。

## Embeddings层：

先过一个nn.embedding层再*根号512，embedding层之后的数据乘上根号512后数据的scale在[-1, 1]附近。
Nn.linear和nn.embedding的区别：
nn.linear相当于是一个线性矩阵乘法，xk+b，输入时连续的向量。
nn.embedding是把weight按照引索取出，相当于一次onehot + nn.linear。输入必须是离散的整型数据。

## PositionalEncoding

位置编码，中间使用的是sin和cos函数计算得到一个注册表，包括了5000的位置。这个是全部模型通用的不会改变的。

## PositionwiseFeedForward 

前馈网络层，两次线性操作 512到2048，结果rellu激活函数之后再dropout，再到512。

## SublayerConnection 

残差连接是先把输入norm之后再通过注意力或或者线性层，之后再与原始输入相加。

## Encoderlayer

输入和输出数据维度是保持一致的，可以循环进行N次。再输出的最后再结果经过一次norm归一化。

## Decoder部分：

`x, memory, src_mask, tgt_mask`

Decode的输入是Encoder的输出，命名为memory。Src_embed是训练样本，是编码器的输入。Tgt_embed是解码器的输入，是标签样本。Src相当于原文，tgt是翻译后的文本。Decoder层需要用masked attention， 维度和输入tgt一样。Decoder第一个sub块的结果之后为第二个attention的Q，第二个attention的KV为encoder 的输出，这三进入多头机制中转化为8个并行矩阵。之后输出维度和输入一致，通过前馈层Norm之后为最后结果，相当于翻译结果。
# Writing 意见

评价：写作要讲故事，要加入自己的思考思想，让文章显得更有深度。