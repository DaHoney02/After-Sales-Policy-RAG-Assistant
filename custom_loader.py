from langchain_community.document_loaders import CSVLoader, TextLoader, UnstructuredWordDocumentLoader, PyPDFLoader, \
    UnstructuredMarkdownLoader
from langchain_core.document_loaders import BaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from unstructured.file_utils.filetype import FileType, detect_filetype
from loguru import logger

class MyCustomLoader(BaseLoader):  #BaseLoader：文档加载器的统一父类，必须实现load（0
    """
    文档加载和分割模块：
    自动识别文件后缀
    根据文件类型自动匹配对应的官方加载器
    自动实例化加载器、内置递归文本分割器
    对外统一load（）方法
    """
    # 支持加载的文件类型
    file_type = {  #类属性，属于整个类，所有实例共用     这是字典格式{键1：值1(元组1，{关键字参数})}
        FileType.CSV: (CSVLoader, {'autodetect_encoding': True}),
        FileType.TXT: (TextLoader, {'autodetect_encoding': True}),
        FileType.DOC: (UnstructuredWordDocumentLoader, {}),
        FileType.DOCX: (UnstructuredWordDocumentLoader, {}),
        FileType.PDF: (PyPDFLoader, {}),
        FileType.MD: (UnstructuredMarkdownLoader, {})
    }

    # 初始化方法，设置文档加载器和文本分割器
    def __init__(self, file_path: str):  #__init__:构造方法
        loader_class, params = self.file_type[detect_filetype(file_path)]  #从file_type的字典中取出对应元组（加载器类，参数字典） 所以有两个变量
        logger.info(f"本文档[{file_path}]需使用文档加载器: {loader_class}")
        self.loader: BaseLoader = loader_class(file_path, **params)  #实例化加载器存入self
        #初始化文本分割器（全局统一切块规则）   RecursiveCharacterTextSplitter（）递归文本分割器
        self.text_splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", " ", ""],
            chunk_size=500,
            chunk_overlap=200,
            length_function=len,
        )

    def lazy_load(self):  #必须写，继承了BaseLoader父类，否则报错
        # 文档的切分加载
        # load_and_split()=load()加载+split()分割+合并  参数=file_path/chunk_size/chunk_overlap
        return self.loader.load_and_split(self.text_splitter) #返回List[Document对象]

    def load(self):
        # 加载
        return self.lazy_load()
